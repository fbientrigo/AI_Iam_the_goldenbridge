"""Compact Anthropic-style Shared Mid-Band TopK SAE for activation steering.

Refs: Templeton et al. (2024) Scaling Monosemanticity; Lindsey et al. (2024) Sparse Crosscoders;
Gao et al. (2024) TopK+AuxK SAE; Tropp & Gilbert (2007) OMP over learned dictionaries.
"""

from __future__ import annotations

import math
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
        w = F.normalize(torch.randn(self.n_latents, self.d_in), dim=-1)
        self.W_dec, self.W_enc = nn.Parameter(w), nn.Parameter(w.T.clone())
        self.b_enc, self.b_dec = nn.Parameter(torch.zeros(self.n_latents)), nn.Parameter(torch.zeros(self.d_in))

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
    helmholtz: bool = True,
) -> tuple[TopKSAE, dict[str, Any]]:
    """Train one shared TopK+AuxK SAE with dimensionless Helmholtz Free Energy F~ = (1-R^2) - T_pop*H~_pop + T_tok*H~_tok."""
    # shortcut: default 2x/14k tokens fits CPU; pass expansion=4 & larger corpus on GPU.
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    u_all = F.normalize(unit_activations.detach().float(), dim=-1, eps=1e-6).to(dev)
    if u_all.shape[0] > max_tokens:
        u_all = u_all[torch.randperm(u_all.shape[0], device=dev)[:max_tokens]]
    n_tokens, d_in = u_all.shape
    n_latents = d_in * expansion
    log_m, var_ref = math.log(n_latents), float((u_all - u_all.mean(0)).pow(2).mean().item()) + 1e-8
    sae = TopKSAE(d_in, n_latents, k).to(dev)
    with torch.no_grad():
        sae.b_dec.copy_(u_all.mean(0))
        sae.normalize_decoder()

    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    k_aux, t0 = min(64, n_latents), time.perf_counter()
    seen = torch.zeros(n_latents, dtype=torch.bool, device=dev)
    for ep in range(epochs):
        seen.zero_()
        cool = 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))
        for ub in u_all[torch.randperm(n_tokens, device=dev)].split(batch_size):
            if ub.shape[0] < 8:
                continue
            u_hat, z, pre = sae(ub)
            err = ub - u_hat
            loss = err.pow(2).mean()
            if helmholtz:
                # Dimensionless Helmholtz Population Free Energy scaled by var_ref (preserves exact MSE Adam conditioning).
                lp = F.log_softmax(((ub - sae.b_dec) @ sae.W_enc + sae.b_enc) / 0.25, dim=-1)
                pb = lp.exp().mean(0).clamp(min=1e-12)
                h_pop_n = -(pb * pb.log()).sum() / log_m
                t_pop = 0.02 * cool * max(0.0, 1.0 - float(h_pop_n.detach()))
                loss = loss - (t_pop * var_ref) * h_pop_n
            seen |= (z > 0).any(0)
            dead = ~seen
            if dead.any():
                av, ai = torch.topk(pre.masked_fill(~dead, 0.0), k=min(k_aux, int(dead.sum().item())), dim=-1)
                loss = loss + (err.detach() - torch.zeros_like(pre).scatter_(-1, ai, av) @ sae.W_dec).pow(2).mean() / 32.0
            opt.zero_grad(); loss.backward()
            if sae.W_dec.grad is not None:
                sae.W_dec.grad.sub_((sae.W_dec.grad * sae.W_dec.data).sum(-1, keepdim=True) * sae.W_dec.data)
            opt.step(); sae.normalize_decoder()

    sae.eval()
    with torch.no_grad():
        chunks, l0_sum, ever = [], 0.0, torch.zeros(n_latents, dtype=torch.bool, device=dev)
        for ub in u_all.split(512):
            uh, zb, _ = sae(ub)
            chunks.append(uh); l0_sum += float((zb > 0).float().sum().item()); ever |= (zb > 0).any(0)
        mse = float((u_all - torch.cat(chunks)).pow(2).mean().item())
        var = float((u_all - u_all.mean(0)).pow(2).mean().item()) + 1e-8
    return sae.cpu(), {
        "d_in": d_in, "n_latents": n_latents, "k": sae.k, "n_tokens": n_tokens, "epochs": epochs,
        "explained_variance": round(1.0 - mse / var, 4), "mse": round(mse, 6),
        "l0": round(l0_sum / max(1, n_tokens), 2), "dead_frac": round(1.0 - float(ever.float().mean().item()), 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def _passage_means(sae: TopKSAE, passages: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([sae.encode(F.normalize(p.float(), dim=-1, eps=1e-6))[0].mean(0) for p in passages])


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
    neg_z = torch.cat([hn_z, neu_z]) if hard_neg_acts else neu_z
    pos_mean, hn_mean, neu_mean, neg_mean = pos_z.mean(0), hn_z.mean(0), neu_z.mean(0), neg_z.mean(0)
    pos_fire, hn_fire, neu_fire = (pos_z > 0).float().mean(0), (hn_z > 0).float().mean(0), (neu_z > 0).float().mean(0)
    cohens_d = (pos_mean - neg_mean) / torch.sqrt(0.5 * (pos_z.var(0) + neg_z.var(0)) + 1e-5)

    norm_mean = lambda xs: torch.cat([F.normalize(p.float(), dim=-1, eps=1e-6) for p in xs]).mean(0)
    pos_u, neu_u = norm_mean(pos_acts), norm_mean(neutral_acts)
    d_clean = F.normalize(pos_u - (0.45 * norm_mean(hard_neg_acts) + 0.55 * neu_u if hard_neg_acts else neu_u), dim=0)

    W_dec = sae.W_dec.detach().float()
    cos_clean = W_dec @ d_clean
    allowed = (pos_mean > hn_mean * 1.05) & (pos_mean > neu_mean * 1.15) & (cos_clean > 0.04)

    selected: list[int] = []
    residual = d_clean.clone()
    for _ in range(top_n):
        dots = (W_dec @ residual).masked_fill(~allowed, -1e9)
        if selected:
            dots[selected] = -1e9
        best = int(torch.argmax(dots).item())
        if float(dots[best].item()) <= 0.02:
            break
        selected.append(best)
        A = W_dec[selected].T
        w = torch.clamp(torch.linalg.lstsq(A, d_clean.unsqueeze(1)).solution.squeeze(1), min=0.0)
        residual = d_clean - A @ w
    if not selected:
        return []

    weights = torch.clamp(torch.linalg.lstsq(W_dec[selected].T, d_clean.unsqueeze(1)).solution.squeeze(1), min=1e-4).tolist()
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


@torch.no_grad()
def _ridge_probe(pos_u: torch.Tensor, neg_u: torch.Tensor, lam: float = 1e-2) -> tuple[torch.Tensor, float, float]:
    """Closed-form L2 Ridge probe on unit residuals (deterministic global optimum, zero Adam loops)."""
    n = min(len(pos_u), len(neg_u), 6000)
    xp = pos_u[torch.linspace(0, len(pos_u) - 1, n).long()].float()
    xn = neg_u[torch.linspace(0, len(neg_u) - 1, n).long()].float()
    X = torch.cat([xp, xn], dim=0)
    mu, y = X.mean(0), torch.cat([torch.ones(n), -torch.ones(n)])
    Xc = X - mu
    w = torch.linalg.solve(Xc.T @ Xc / len(X) + lam * torch.eye(X.shape[1]), (Xc.T @ y) / len(X))
    d = F.normalize(w, dim=0, eps=1e-8)
    tau = float((mu @ d).item())
    acc = float((((X @ d) > tau) == (y > 0)).float().mean().item())
    return d.cpu(), tau, round(acc, 4)


def fit_activation_gate(
    code_u: torch.Tensor, prose_u: torch.Tensor, sub_u: torch.Tensor, start_u: torch.Tensor
) -> dict[str, Any]:
    """Fit closed-form residual-stream Ridge probes (d_code, d_subword) — ZERO string hacks, ZERO SVD."""
    d_code, tau_code, acc_code = _ridge_probe(code_u, prose_u)
    d_sub, tau_sub, acc_sub = _ridge_probe(sub_u, start_u)
    return {
        "d_code": d_code, "tau_code": tau_code, "acc_code": acc_code,
        "d_subword": d_sub, "tau_subword": tau_sub, "acc_subword": acc_sub,
    }


@torch.no_grad()
def sae_clamp_residual(
    x: torch.Tensor, sae: TopKSAE, feature_ids: list[int], targets: list[float],
    gate: float = 1.0, preserve_norm: bool = True, act_gate: dict[str, Any] | None = None,
    ridge_strength: float = 1.0, ridge_shift: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact TopK SAE error-preserving clamp + pure activation-space Ridge gate + L2 norm restore (INV-03)."""
    if not feature_ids or gate <= 0.0 or all(t <= 0.0 for t in targets):
        return x, {"max_delta": 0.0}
    orig_dtype, xf = x.dtype, x.float()
    if sae.W_dec.device != xf.device:
        sae.to(xf.device)
    orig_norm = xf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    u = xf / orig_norm
    idx_t = torch.tensor(feature_ids, dtype=torch.long, device=xf.device)
    delta = torch.clamp(torch.tensor(targets, dtype=torch.float32, device=xf.device) - sae.encode(u)[0][..., idx_t], min=0.0) * float(gate)
    if float(delta.max().item()) <= 0.0:
        return x, {"max_delta": 0.0}
    r = max(0.0, min(1.0, float(ridge_strength)))
    if act_gate is not None:
        d_c = act_gate["d_code"].to(device=xf.device, dtype=torch.float32)
        d_s = act_gate["d_subword"].to(device=xf.device, dtype=torch.float32)
        g_code = torch.sigmoid(-28.0 * ((u @ d_c) - (float(act_gate["tau_code"]) + float(ridge_shift))))
        g_sub = torch.sigmoid(-16.0 * ((u @ d_s) - float(act_gate["tau_subword"])))
        delta = delta * (((1.0 - r) + r * g_code) * g_sub).unsqueeze(-1)
    u_new = u + delta @ sae.W_dec[idx_t].to(device=xf.device, dtype=torch.float32)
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
