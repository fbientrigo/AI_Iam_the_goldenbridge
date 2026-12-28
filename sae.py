"""Compact Anthropic-style Shared Mid-Band TopK SAE for CPU activation steering.

Refs: Templeton et al. (2024) Scaling Monosemanticity; Lindsey et al. (2024) Sparse Crosscoders;
Gao et al. (2024) TopK+AuxK SAE; Tropp & Gilbert (2007) OMP over learned dictionaries.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SAE_VERSION = 3


class TopKSAE(nn.Module):
    """Overcomplete TopK Sparse Autoencoder with unit-norm decoder features."""

    def __init__(self, d_in: int, n_latents: int, k: int = 16) -> None:
        super().__init__()
        self.d_in, self.n_latents = int(d_in), int(n_latents)
        self.k = min(int(k), self.n_latents)
        w_dec = F.normalize(torch.randn(self.n_latents, self.d_in), dim=-1)
        self.W_dec = nn.Parameter(w_dec)
        self.W_enc = nn.Parameter(w_dec.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(self.n_latents))
        self.b_dec = nn.Parameter(torch.zeros(self.d_in))

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1, eps=1e-8)

    def encode(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = F.relu((u - self.b_dec) @ self.W_enc + self.b_enc)
        vals, idxs = torch.topk(pre, k=self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idxs, vals), pre

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre = self.encode(u)
        return self.decode(z), z, pre


def train_shared_sae(
    unit_activations: torch.Tensor, expansion: int = 2, k: int = 16,
    epochs: int = 20, batch_size: int = 512, lr: float = 2e-3, max_tokens: int = 14000, seed: int = 42,
) -> tuple[TopKSAE, dict[str, Any]]:
    """Train one shared TopK SAE on unit-normalized residual activations [N, D] across mid-layers."""
    # shortcut: 2x shared TopK SAE trained on curated local Spanish+code corpus instead of web-scale tokens;
    # upgrade width and corpus size when a GPU is available.
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    u_all = F.normalize(unit_activations.detach().float(), dim=-1, eps=1e-6).to(dev)
    if u_all.shape[0] > max_tokens:
        u_all = u_all[torch.randperm(u_all.shape[0], device=dev)[:max_tokens]]
    n_tokens, d_in = u_all.shape
    n_latents = d_in * expansion
    sae = TopKSAE(d_in=d_in, n_latents=n_latents, k=k).to(dev)
    with torch.no_grad():
        sae.b_dec.copy_(u_all.mean(dim=0))
        sae.normalize_decoder()

    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    k_aux, aux_coef, t0 = min(64, n_latents), 1.0 / 32.0, time.perf_counter()
    seen_active = torch.zeros(n_latents, dtype=torch.bool, device=dev)
    for _ in range(epochs):
        perm = torch.randperm(n_tokens, device=dev)
        seen_active.zero_()
        for start in range(0, n_tokens, batch_size):
            ub = u_all[perm[start : start + batch_size]]
            if ub.shape[0] < 8:
                continue
            u_hat, z, pre = sae(ub)
            err = ub - u_hat
            loss = err.pow(2).mean()
            seen_active |= (z > 0).any(dim=0)
            dead = ~seen_active
            if dead.any():
                av, ai = torch.topk(pre.masked_fill(~dead, 0.0), k=min(k_aux, int(dead.sum().item())), dim=-1)
                loss = loss + aux_coef * (err.detach() - torch.zeros_like(pre).scatter_(-1, ai, av) @ sae.W_dec).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            if sae.W_dec.grad is not None:
                sae.W_dec.grad.sub_((sae.W_dec.grad * sae.W_dec.data).sum(dim=-1, keepdim=True) * sae.W_dec.data)
            opt.step()
            sae.normalize_decoder()

    sae.eval()
    with torch.no_grad():
        chunks, l0_sum, ever = [], 0.0, torch.zeros(n_latents, dtype=torch.bool, device=dev)
        for start in range(0, n_tokens, 512):
            uh, zb, _ = sae(u_all[start : start + 512])
            chunks.append(uh)
            l0_sum += float((zb > 0).float().sum().item())
            ever |= (zb > 0).any(dim=0)
        mse = float((u_all - torch.cat(chunks, dim=0)).pow(2).mean().item())
        var = float((u_all - u_all.mean(dim=0)).pow(2).mean().item()) + 1e-8
    sae.cpu()
    return sae, {
        "d_in": d_in, "n_latents": n_latents, "k": sae.k, "n_tokens": n_tokens, "epochs": epochs,
        "explained_variance": round(1.0 - mse / var, 4), "mse": round(mse, 6),
        "l0": round(l0_sum / max(1, n_tokens), 2), "dead_frac": round(1.0 - float(ever.float().mean().item()), 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def _passage_means(sae: TopKSAE, passages: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([sae.encode(F.normalize(p.float(), dim=-1, eps=1e-6))[0].mean(dim=0) for p in passages], dim=0)


@torch.no_grad()
def discover_sae_features(
    sae: TopKSAE, pos_acts: list[torch.Tensor], hard_neg_acts: list[torch.Tensor],
    neutral_acts: list[torch.Tensor], W_U: torch.Tensor, tokenizer: Any,
    keywords: list[str], final_norm: nn.Module | None = None, top_n: int = 16,
) -> list[dict[str, Any]]:
    """Select non-redundant monosemantic SAE atoms via hard-negative OMP + RMSNorm Logit Lens."""
    pos_z = _passage_means(sae, pos_acts)
    hn_z = _passage_means(sae, hard_neg_acts) if hard_neg_acts else torch.zeros(1, sae.n_latents)
    neu_z = _passage_means(sae, neutral_acts)
    neg_z = torch.cat([hn_z, neu_z], dim=0) if hard_neg_acts else neu_z
    pos_mean, hn_mean, neu_mean, neg_mean = pos_z.mean(0), hn_z.mean(0), neu_z.mean(0), neg_z.mean(0)
    pos_fire, hn_fire, neu_fire = (pos_z > 0).float().mean(0), (hn_z > 0).float().mean(0), (neu_z > 0).float().mean(0)
    cohens_d = (pos_mean - neg_mean) / torch.sqrt(0.5 * (pos_z.var(0) + neg_z.var(0)) + 1e-5)

    pos_u = torch.cat([F.normalize(p.float(), dim=-1, eps=1e-6) for p in pos_acts], dim=0).mean(0)
    hn_u = torch.cat([F.normalize(p.float(), dim=-1, eps=1e-6) for p in hard_neg_acts], dim=0).mean(0) if hard_neg_acts else torch.zeros_like(pos_u)
    neu_u = torch.cat([F.normalize(p.float(), dim=-1, eps=1e-6) for p in neutral_acts], dim=0).mean(0)
    d_clean = F.normalize(pos_u - (0.45 * hn_u + 0.55 * neu_u if hard_neg_acts else neu_u), dim=0)

    W_dec = sae.W_dec.detach().float()
    cos_clean = W_dec @ d_clean
    allowed = (pos_mean > hn_mean * 1.05) & (pos_mean > neu_mean * 1.15) & (cos_clean > 0.04)

    selected: list[int] = []
    residual = d_clean.clone()
    for _ in range(top_n):
        dots = (W_dec @ residual).masked_fill(~allowed, -1e9)
        for s in selected:
            dots[s] = -1e9
        best = int(torch.argmax(dots).item())
        if float(dots[best].item()) <= 0.02:
            break
        selected.append(best)
        A = W_dec[selected].T
        w = torch.clamp(torch.linalg.lstsq(A, d_clean.unsqueeze(1)).solution.squeeze(1), min=0.0)
        residual = d_clean - A @ w
    if not selected:
        return []

    A = W_dec[selected].T
    weights = torch.clamp(torch.linalg.lstsq(A, d_clean.unsqueeze(1)).solution.squeeze(1), min=1e-4).tolist()
    W_U_f, features = W_U.detach().float(), []
    for idx_t, omp_w in zip(selected, weights):
        v = W_dec[idx_t].unsqueeze(0)
        if final_norm is not None:
            p_fn = next(final_norm.parameters())
            v = final_norm(v.to(device=p_fn.device, dtype=p_fn.dtype)).float().cpu()
        top_tokens = [tokenizer.decode([tid]) for tid in torch.topk(W_U_f @ v[0], 10).indices.tolist()]
        if any("\ufffd" in tok for tok in top_tokens):
            continue
        features.append({
            "feature_id": int(idx_t), "omp_weight": round(float(omp_w), 4),
            "cohens_d": round(float(cohens_d[idx_t].item()), 3), "cos_clean": round(float(cos_clean[idx_t].item()), 3),
            "pos_fire_rate": round(float(pos_fire[idx_t].item()), 3),
            "hard_neg_fire_rate": round(float(hn_fire[idx_t].item()), 3),
            "neutral_fire_rate": round(float(neu_fire[idx_t].item()), 3),
            "pos_mean": round(float(pos_mean[idx_t].item()), 4), "hard_neg_mean": round(float(hn_mean[idx_t].item()), 4),
            "neutral_mean": round(float(neu_mean[idx_t].item()), 4),
            "top_tokens": [t.strip() or repr(t) for t in top_tokens[:6]],
        })
    return features


def fit_activation_gate(
    code_u: torch.Tensor, prose_u: torch.Tensor, sub_u: torch.Tensor, start_u: torch.Tensor, steps: int = 200, lr: float = 0.2
) -> dict[str, Any]:
    """Fit pure residual-stream linear probes (d_code, d_subword) + SVD protected basis (ZERO string hacks)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def _fit_probe(pos_u: torch.Tensor, neg_u: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        np_, nn_ = min(len(pos_u), 10000), min(len(neg_u), 10000)
        xp = pos_u[torch.randperm(len(pos_u))[:np_]].to(dev)
        xn = neg_u[torch.randperm(len(neg_u))[:nn_]].to(dev)
        X = torch.cat([xp, xn], dim=0)
        y = torch.cat([torch.ones(np_, device=dev), torch.zeros(nn_, device=dev)], dim=0)
        w = nn.Parameter(F.normalize(xp.mean(0) - xn.mean(0), dim=0).clone())
        b = nn.Parameter(torch.zeros(1, device=dev))
        opt = torch.optim.Adam([w, b], lr=lr)
        for _ in range(steps):
            loss = F.binary_cross_entropy_with_logits(X @ w + b, y) + 1e-3 * w.pow(2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            wn = float(w.norm().item()) + 1e-8
            acc = float((((X @ w + b) > 0).float() == y).float().mean().item())
            return (w / wn).cpu(), float((-b / wn).item()), round(acc, 4)

    d_code, tau_code, acc_code = _fit_probe(code_u, prose_u)
    d_sub, tau_sub, acc_sub = _fit_probe(sub_u, start_u)
    prot = torch.cat([code_u[:4000], sub_u[:4000]], dim=0)
    _, _, vh = torch.linalg.svd((prot - prot.mean(0, keepdim=True)).to(dev), full_matrices=False)
    return {
        "d_code": d_code, "tau_code": tau_code, "acc_code": acc_code,
        "d_subword": d_sub, "tau_subword": tau_sub, "acc_subword": acc_sub,
        "U_prot": vh[:16].T.cpu(),
    }


@torch.no_grad()
def sae_clamp_residual(
    x: torch.Tensor, sae: TopKSAE, feature_ids: list[int], targets: list[float],
    gate: float = 1.0, preserve_norm: bool = True, act_gate: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact TopK SAE error-preserving clamp + pure activation-space gate + L2 norm restore (INV-03)."""
    if not feature_ids or gate <= 0.0 or all(t <= 0.0 for t in targets):
        return x, {"max_delta": 0.0}
    orig_dtype, xf = x.dtype, x.float()
    if sae.W_dec.device != xf.device:
        sae.to(xf.device)
    orig_norm = xf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    u = xf / orig_norm
    z, _ = sae.encode(u)
    idx_t = torch.tensor(feature_ids, dtype=torch.long, device=xf.device)
    delta = torch.clamp(torch.tensor(targets, dtype=torch.float32, device=xf.device) - z[..., idx_t], min=0.0) * float(gate)
    if float(delta.max().item()) <= 0.0:
        return x, {"max_delta": 0.0}
    W_eff = sae.W_dec[idx_t].to(device=xf.device, dtype=torch.float32)
    if act_gate is not None:
        if "U_prot" in act_gate:
            U = act_gate["U_prot"].to(device=xf.device, dtype=torch.float32)
            W_eff = F.normalize(W_eff - 0.55 * (W_eff @ U) @ U.T, dim=-1, eps=1e-6)
        d_c = act_gate["d_code"].to(device=xf.device, dtype=torch.float32)
        d_s = act_gate["d_subword"].to(device=xf.device, dtype=torch.float32)
        g_int = torch.sigmoid(-28.0 * ((u @ d_c) - float(act_gate["tau_code"]))) * torch.sigmoid(-16.0 * ((u @ d_s) - float(act_gate["tau_subword"])))
        delta = delta * g_int.unsqueeze(-1)
    u_new = u + delta @ W_eff
    if preserve_norm:
        u_new = u_new / u_new.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return (u_new * orig_norm).to(dtype=orig_dtype), {"max_delta": round(float(delta.max().item()), 4)}


def save_sae_bundle(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_sae_bundle(path: Path, expected_model: str, expected_layers: list[int]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("version") != SAE_VERSION or data.get("model_name") != expected_model or data.get("layers") != expected_layers:
        return None
    sae = TopKSAE(data["metrics"]["d_in"], data["metrics"]["n_latents"], data["metrics"]["k"])
    sae.load_state_dict(data["state_dict"])
    sae.eval()
    data["sae"] = sae
    return data
