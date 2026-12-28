"""Golden Bridge Lite (~155 líneas): versión 100 % mecanística para alumnos (CPU o GPU Colab).

CERO trucos de system prompt (INV-01) y CERO hacks de regex/strings en inferencia:
1) cargar modelo pequeño (ej. LiquidAI/LFM2-350M) + LoRA opcional,
2) recolectar activaciones unitarias de capas medias con PyTorch forward hooks,
3) entrenar un TopK Sparse Autoencoder (SAE) estilo Anthropic,
4) ajustar una compuerta puramente geométrica sobre el residual stream u (u·d_code y u·d_subword),
5) inyectar el concepto preservando error y norma L2 (INV-03) usando solo álgebra lineal sobre u.
"""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_NEUTRO = "Eres un asistente útil y conversacional. Responde siempre en español claro y natural."


class TopKSAE(nn.Module):
    """Sparse Autoencoder minimalista: solo k features activas por token."""

    def __init__(self, d_in: int, expansion: int = 3, k: int = 16) -> None:
        super().__init__()
        self.k, n = k, d_in * expansion
        w = F.normalize(torch.randn(n, d_in), dim=-1)
        self.W_dec, self.W_enc = nn.Parameter(w), nn.Parameter(w.T.clone())
        self.b_enc, self.b_dec = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(d_in))

    def encode(self, u: torch.Tensor) -> torch.Tensor:
        pre = F.relu((u - self.b_dec) @ self.W_enc + self.b_enc)
        vals, idxs = torch.topk(pre, k=self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idxs, vals)

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(u)
        return z @ self.W_dec + self.b_dec, z


def cargar_modelo(ruta_o_repo: str, device: str = "auto", lora_path: str | Path | None = None):
    """Carga un modelo CausalLM (LFM2-350M, Qwen2.5-0.5B, etc.) y fusiona un LoRA opcional."""
    dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    dtype = torch.float16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(ruta_o_repo)
    model = AutoModelForCausalLM.from_pretrained(ruta_o_repo, dtype=dtype, device_map=dev, use_kernels=False)
    if lora_path and Path(lora_path).exists():
        data = torch.load(lora_path, map_location="cpu", weights_only=False)
        mods, scale = dict(model.named_modules()), float(data["alpha"]) / float(data["rank"])
        for name, (A, B) in data["deltas"].items():
            if name in mods:
                w = mods[name].weight.data
                w.add_((scale * (B.float() @ A.float())).to(device=w.device, dtype=w.dtype))
    model.eval()
    n_capas = int(model.config.num_hidden_layers)
    capas_medias = sorted({max(2, round(n_capas * r)) for r in (0.44, 0.50, 0.56, 0.69)})
    return model, tok, dev, capas_medias


@torch.no_grad()
def extraer_activaciones(model, tok, textos: list[str], capas: list[int], device: str) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Extrae activaciones residuales unitarias [T, D] y máscaras de continuación intra-palabra (solo para entrenar)."""
    salidas, mascaras, actual, hooks = [], [], {}, []
    for c in capas:
        hooks.append(model.model.layers[c].register_forward_hook(
            lambda _m, _i, out, ci=c: actual.__setitem__(ci, (out[0] if isinstance(out, tuple) else out)[0, 1:].float().cpu())
        ))
    try:
        for txt in textos:
            actual.clear()
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=128)
            ids = enc["input_ids"][0].tolist()
            tks = [tok.decode([tid]) for tid in ids]
            flags = [bool(p + 1 < len(tks) and tks[p + 1] and not tks[p + 1][0].isspace() and tks[p + 1].strip().isalpha()) for p in range(1, len(ids))]
            model(**{k: v.to(device) for k, v in enc.items()}, use_cache=False)
            salidas.append(torch.cat([F.normalize(actual[c], dim=-1, eps=1e-6) for c in capas], dim=0))
            mascaras.append(torch.tensor(flags, dtype=torch.bool).repeat(len(capas)))
    finally:
        for h in hooks:
            h.remove()
    return salidas, mascaras


def entrenar_sae(act_list: list[torch.Tensor], expansion: int = 3, k: int = 16, epochs: int = 25, seed: int = 42):
    """Entrena un TopK SAE compartido sobre todas las activaciones unitarias recolectadas."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    u = torch.cat(act_list, dim=0).to(dev)
    sae = TopKSAE(d_in=u.shape[-1], expansion=expansion, k=k).to(dev)
    with torch.no_grad():
        sae.b_dec.copy_(u.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=2e-3)
    for _ in range(epochs):
        for batch in u[torch.randperm(len(u), device=dev)].split(512):
            if len(batch) < 8:
                continue
            loss = (batch - sae(batch)[0]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                sae.W_dec.data = F.normalize(sae.W_dec.data, dim=-1, eps=1e-8)
    sae.eval()
    with torch.no_grad():
        r2 = 1.0 - float((u - sae(u)[0]).pow(2).mean() / ((u - u.mean(0)).pow(2).mean() + 1e-8))
    return sae.cpu(), round(r2, 4)


def entrenar_compuerta_interna(code_acts: list[torch.Tensor], prose_acts: list[torch.Tensor], prose_sub_masks: list[torch.Tensor]) -> dict:
    """Ajusta 2 probes lineales (d_code, d_subword) en el residual stream u: cero regex/strings en inferencia."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def _probe(pos_u: torch.Tensor, neg_u: torch.Tensor):
        X = torch.cat([pos_u[:4000], neg_u[:4000]], dim=0).to(dev)
        y = torch.cat([torch.ones(min(len(pos_u), 4000)), torch.zeros(min(len(neg_u), 4000))]).to(dev)
        w = nn.Parameter(F.normalize(pos_u.mean(0) - neg_u.mean(0), dim=0).to(dev))
        b = nn.Parameter(torch.zeros(1, device=dev))
        opt = torch.optim.Adam([w, b], lr=0.2)
        for _ in range(180):
            loss = F.binary_cross_entropy_with_logits(X @ w + b, y) + 1e-3 * w.pow(2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            wn = float(w.norm().item()) + 1e-8
            acc = float((((X @ w + b) > 0).float() == y).float().mean().item())
            return (w / wn).cpu(), float((-b / wn).item()), round(acc, 4)

    code_u, prose_u = torch.cat(code_acts), torch.cat(prose_acts)
    m = torch.cat(prose_sub_masks)
    d_code, tau_code, acc_code = _probe(code_u, prose_u)
    d_sub, tau_sub, acc_sub = _probe(prose_u[m], prose_u[~m])
    return {"d_code": d_code, "tau_code": tau_code, "acc_code": acc_code, "d_subword": d_sub, "tau_subword": tau_sub, "acc_subword": acc_sub}


@torch.no_grad()
def elegir_features(sae: TopKSAE, pos_acts: list[torch.Tensor], neg_acts: list[torch.Tensor], top_n: int = 8) -> list[int]:
    """Elige features del SAE que disparan más en el concepto que en los negativos/hard negatives."""
    sae.cpu()
    pos_z = torch.stack([sae.encode(a).mean(0) for a in pos_acts]).mean(0)
    neg_z = torch.stack([sae.encode(a).mean(0) for a in neg_acts]).mean(0)
    d_clean = F.normalize(torch.cat(pos_acts).mean(0) - torch.cat(neg_acts).mean(0), dim=0)
    score = (sae.W_dec.detach() @ d_clean).masked_fill((pos_z <= neg_z * 1.15), -1e9)
    return torch.topk(score, k=top_n).indices.tolist()


@torch.no_grad()
def generar_con_sae(model, tok, prompt: str, sae: TopKSAE, capas: list[int], feat_ids: list[int],
                    device: str, fuerza: float = 1.9, compuerta_interna: dict | None = None, max_new_tokens: int = 100) -> str:
    """Genera texto con clamping SAE 100 % en espacio de activaciones (INV-03, cero hacks de strings)."""
    sae.to(device)
    idx_t = torch.tensor(feat_ids, dtype=torch.long, device=device)
    dir_norm = float(sae.W_dec[idx_t].sum(0).norm().item())
    tgt = torch.full((len(feat_ids),), (fuerza * 0.122) / max(dir_norm, 1e-6), device=device)
    d_c = compuerta_interna["d_code"].to(device) if compuerta_interna else None
    d_s = compuerta_interna["d_subword"].to(device) if compuerta_interna else None
    hooks = []
    if fuerza > 0 and feat_ids:
        for c in capas:
            def hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                is_pre = h.shape[1] > 1
                sl = h[:, -1:, :].float() if is_pre else h.float()
                norm = sl.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                u = sl / norm
                delta = torch.clamp(tgt - sae.encode(u)[..., idx_t], min=0.0) * (0.45 if is_pre else 1.0)
                if d_c is not None and d_s is not None:
                    g = torch.sigmoid(-28.0 * ((u @ d_c) - compuerta_interna["tau_code"])) * torch.sigmoid(-16.0 * ((u @ d_s) - compuerta_interna["tau_subword"]))
                    delta = delta * g.unsqueeze(-1)
                u_new = F.normalize(u + delta @ sae.W_dec[idx_t], dim=-1, eps=1e-6)
                h_new = h.clone()
                if is_pre:
                    h_new[:, -1:, :] = (u_new * norm).to(h.dtype)
                else:
                    h_new = (u_new * norm).to(h.dtype)
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
            hooks.append(model.model.layers[c].register_forward_hook(hook))
    try:
        msgs = [{"role": "system", "content": SYSTEM_NEUTRO}, {"role": "user", "content": prompt}]
        inp = {k: v.to(device) for k, v in tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").items()}
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.15, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    finally:
        for h in hooks:
            h.remove()
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
