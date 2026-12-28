"""Golden Bridge Lite (~130 líneas): versión simplificada para alumnos novatos (CPU o GPU Colab).

Reemplaza las ~1.500 líneas del laboratorio completo por 5 funciones simples para:
1) cargar un modelo pequeño (ej. LiquidAI/LFM2-350M o Qwen2.5-0.5B-Instruct) + LoRA opcional,
2) recolectar activaciones de capas medias con PyTorch forward hooks,
3) entrenar un TopK Sparse Autoencoder (SAE) estilo Anthropic,
4) filtrar correlaciones espurias usando hard negatives (pos > hard_neg),
5) inyectar el concepto preservando error, norma L2 (INV-03) y sintaxis Python.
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

    def __init__(self, d_in: int, expansion: int = 2, k: int = 16) -> None:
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
def extraer_activaciones(model, tok, textos: list[str], capas: list[int], device: str) -> list[torch.Tensor]:
    """Extrae activaciones residuales unitarias [T, D] de las capas medias para cada texto."""
    salidas, actual, hooks = [], {}, []
    for c in capas:
        hooks.append(model.model.layers[c].register_forward_hook(
            lambda _m, _i, out, ci=c: actual.__setitem__(ci, (out[0] if isinstance(out, tuple) else out)[0, 1:].float().cpu())
        ))
    try:
        for txt in textos:
            actual.clear()
            enc = {k: v.to(device) for k, v in tok(txt, return_tensors="pt", truncation=True, max_length=128).items()}
            model(**enc, use_cache=False)
            salidas.append(torch.cat([F.normalize(actual[c], dim=-1, eps=1e-6) for c in capas], dim=0))
    finally:
        for h in hooks:
            h.remove()
    return salidas


def entrenar_sae(act_list: list[torch.Tensor], expansion: int = 2, k: int = 16, epochs: int = 20, seed: int = 42):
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
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.W_dec.data = F.normalize(sae.W_dec.data, dim=-1, eps=1e-8)
    sae.eval()
    with torch.no_grad():
        r2 = 1.0 - float((u - sae(u)[0]).pow(2).mean() / ((u - u.mean(0)).pow(2).mean() + 1e-8))
    return sae.cpu(), round(r2, 4)


@torch.no_grad()
def elegir_features(sae: TopKSAE, pos_acts: list[torch.Tensor], neg_acts: list[torch.Tensor], top_n: int = 10) -> list[int]:
    """Elige features del SAE que disparan más en el concepto que en los negativos/hard negatives."""
    sae.cpu()
    pos_z = torch.stack([sae.encode(a).mean(0) for a in pos_acts]).mean(0)
    neg_z = torch.stack([sae.encode(a).mean(0) for a in neg_acts]).mean(0)
    d_clean = F.normalize(torch.cat(pos_acts).mean(0) - torch.cat(neg_acts).mean(0), dim=0)
    score = (sae.W_dec.detach() @ d_clean).masked_fill((pos_z <= neg_z * 1.15), -1e9)
    return torch.topk(score, k=top_n).indices.tolist()


_SHORT_SAFE = {"a", "y", "o", "e", "u", "el", "la", "de", "en", "es", "un", "al", "lo", "se", "su", "si", "sí", "no", "con", "por", "sin", "son", "del", "los", "las", "una", "uno", "que"}
_BAD_ENDINGS = set("bcfghjkmpqtvwx")


def _es_tallo_incompleto(tok_str: str) -> bool:
    """Evita empujar el SAE a mitad de una palabra BPE en español (protege la ortografía)."""
    s = tok_str.strip()
    if not s or not s.isalpha():
        return False
    low = s.lower()
    return (not tok_str[0].isspace()) or (len(low) <= 3 and low not in _SHORT_SAFE) or (len(low) >= 2 and low[-1] in _BAD_ENDINGS)


@torch.no_grad()
def generar_con_sae(model, tok, prompt: str, sae: TopKSAE, capas: list[int], feat_ids: list[int],
                    device: str, fuerza: float = 1.75, proteger_codigo: bool = True, max_new_tokens: int = 100) -> str:
    """Genera texto con clamping SAE preservando error + norma L2 (INV-03), ortografía y código Python."""
    sae.to(device)
    es_codigo = proteger_codigo and any(w in prompt.lower() for w in ("python", "función ", "funcion ", "def ", "código", "codigo"))
    idx_t = torch.tensor(feat_ids, dtype=torch.long, device=device)
    dir_norm = float(sae.W_dec[idx_t].sum(0).norm().item())
    tgt = torch.full((len(feat_ids),), (fuerza * 0.122) / max(dir_norm, 1e-6), device=device)
    recientes, hooks = [], []
    if fuerza > 0 and feat_ids and not es_codigo:
        hooks.append(model.model.embed_tokens.register_forward_pre_hook(
            lambda _m, inp: recientes.append(tok.decode([int(inp[0][0, -1].item())])) if inp[0].shape[1] == 1 else None
        ))
        for c in capas:
            def hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                is_pre = h.shape[1] > 1
                gate = 0.40 if is_pre else (0.0 if (recientes and _es_tallo_incompleto(recientes[-1])) else 1.0)
                if gate <= 0.0:
                    return out
                sl = h[:, -1:, :].float() if is_pre else h.float()
                norm = sl.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                u = sl / norm
                delta = torch.clamp(tgt - sae.encode(u)[..., idx_t], min=0.0) * gate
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
