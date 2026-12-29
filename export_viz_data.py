"""Export 100% real measured geometry, LoRA ΔW norms/SVD, raw neurons & SAE features for the 3Blue1Brown 3D visualizer.

Reads the real v4 models + adapters/*.pt + saes/*_mid_sae.pt and writes compact JSON to `static/viz_data.json`
(zero fake dots, zero .pt binaries needed in browser).
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from concepts import CONCEPTS, NEUTRAL_PASSAGES, SAE_GENERAL_CORPUS
from engine import ADAPTERS_DIR, GoldenBridgeEngine, SteeringConfig, resolve_model_path
from sae import TopKSAE


def _round_list(xs: list[float], nd: int = 4) -> list[float]:
    return [round(float(x), nd) for x in xs]


@torch.no_grad()
def export_model(model_name: str, device: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    mpath = resolve_model_path(model_name)
    dtype = "float16" if device == "cuda" else "float32"

    # 1. Inspect real LoRA adapter ΔW = (alpha/r) * B @ A against real base weights W
    eng = GoldenBridgeEngine(mpath, dtype=dtype, device=device, load_code_lora=False)
    total_params = sum(p.numel() for p in eng.model.parameters())
    spot_layer = eng.sae_layers[1] if len(eng.sae_layers) > 1 else eng.sae_layers[0]

    adapter_path = ADAPTERS_DIR / f"{model_name}_code_lora.pt"
    lora_layer_rel = [0.0] * eng.num_layers
    lora_layer_counts = [0] * eng.num_layers
    lora_spot_modules: list[dict[str, Any]] = []
    lora_singular_vals: list[float] = []
    lora_params = 0
    lora_meta: dict[str, Any] = {}

    if adapter_path.exists():
        ad = torch.load(adapter_path, map_location="cpu", weights_only=False)
        scale = float(ad.get("alpha", 32.0)) / float(ad.get("rank", 16))
        lora_meta = {
            "rank": int(ad.get("rank", 16)),
            "alpha": float(ad.get("alpha", 32.0)),
            "loss_mode": str(ad.get("loss_mode", "helmholtz")),
            "best_epoch": int(ad.get("best_epoch", 0)),
            "best_dev_nll": float(ad.get("best_dev_nll", 0.0)),
        }
        mods = dict(eng.model.named_modules())
        for name, (A, B) in ad.get("deltas", {}).items():
            lora_params += A.numel() + B.numel()
            if name not in mods or not hasattr(mods[name], "weight"):
                continue
            w_base = mods[name].weight.detach().float().cpu()
            dw = scale * (B.float() @ A.float())
            rel = float(dw.norm().item() / (w_base.norm().item() + 1e-8))
            # Parse layer index from module path (e.g. model.layers.8.feed_forward.w2)
            parts = name.split(".")
            li = next((int(parts[i + 1]) for i in range(len(parts) - 1) if parts[i] == "layers" and parts[i + 1].isdigit()), -1)
            if 0 <= li < eng.num_layers:
                lora_layer_rel[li] += rel
                lora_layer_counts[li] += 1
            if li == spot_layer:
                short_m = parts[-1]
                lora_spot_modules.append({
                    "module": short_m,
                    "shape": list(w_base.shape),
                    "rel_delta_pct": round(rel * 100.0, 3),
                    "base_norm": round(float(w_base.norm().item()), 2),
                    "delta_norm": round(float(dw.norm().item()), 3),
                })
                # Exact top-16 singular values of ΔW on the main MLP/out projection
                if short_m in ("w2", "down_proj") or not lora_singular_vals:
                    sv = torch.linalg.svdvals(dw)[: int(ad.get("rank", 16))].tolist()
                    lora_singular_vals = _round_list(sv, 4)

        lora_layer_rel = [round((s / max(1, c)) * 100.0, 3) for s, c in zip(lora_layer_rel, lora_layer_counts)]
        # Now merge LoRA weights into the live model for post-LoRA residual geometry
        eng._apply_lora_adapter(adapter_path)

    # 2. Load real cached SAE + Ridge act_gates + raw MLP probes
    sae_b = eng.discover_sae(force=False)
    sae: TopKSAE = sae_b["sae"]
    act_gate = sae_b.get("act_gates", {}).get(spot_layer)
    if act_gate is None:
        raise RuntimeError(f"Missing act_gates on layer {spot_layer} for {model_name}")

    # Load or compute lightweight raw neuron probe (so we have REAL polysemantic neuron + Logit Lens!)
    probes = eng.discover_concepts(force=False)
    W_U = eng.model.get_output_embeddings().weight.detach().float().cpu()
    final_norm = getattr(eng.model.model, "embedding_norm", None) or getattr(eng.model.model, "norm", None)

    raw_neurons: dict[str, dict[str, Any]] = {}
    for cid in ("golden_gate", "quantum", "dna"):
        top_n = probes[cid]["top_global_neurons"][0]
        li_n, ni = int(top_n["layer"]), int(top_n["neuron"])
        layer_mod = eng.model.model.layers[li_n]
        down_mod = getattr(getattr(layer_mod, "feed_forward", None), "w2", None) or getattr(getattr(layer_mod, "mlp", None), "down_proj", None)
        w_col = F.normalize(down_mod.weight.detach().float().cpu()[:, ni], dim=0, eps=1e-6)
        v_ll = w_col.unsqueeze(0)
        if final_norm is not None:
            p_fn = next(final_norm.parameters())
            v_ll = final_norm(v_ll.to(device=p_fn.device, dtype=p_fn.dtype)).float().cpu()
        toks = [eng.tokenizer.decode([tid]).strip() or repr(eng.tokenizer.decode([tid])) for tid in torch.topk(W_U @ v_ll[0], 6).indices.tolist()]
        raw_neurons[cid] = {
            "layer": li_n, "neuron": ni, "cohens_d": top_n["cohens_d"],
            "top_tokens": toks, "vec": w_col,
        }

    # 3. Collect REAL token residual vectors u at `spot_layer` for prose, Python code, and concepts
    prose_texts = list(NEUTRAL_PASSAGES[:10])
    code_texts = [t for t in SAE_GENERAL_CORPUS if "```" in t][:8]
    concept_samples = {cid: CONCEPTS[cid].positive[:4] for cid in ("golden_gate", "quantum", "dna")}
    hn_samples = CONCEPTS["golden_gate"].hard_negatives[:4]

    def _collect_tokens(texts: list[str], kind: str, limit: int) -> list[dict[str, Any]]:
        out_items: list[dict[str, Any]] = []
        buf: list[torch.Tensor] = []
        h = eng.model.model.layers[spot_layer].register_forward_hook(
            lambda _m, _i, out: buf.append((out[0] if isinstance(out, tuple) else out)[0].float().cpu())
        )
        try:
            for txt in texts:
                buf.clear()
                enc = eng.tokenizer(txt, return_tensors="pt", truncation=True, max_length=72)
                ids = enc["input_ids"][0].tolist()
                eng.model(**{k: v.to(eng.device) for k, v in enc.items()}, use_cache=False)
                acts = F.normalize(buf[0], dim=-1, eps=1e-6)
                step = max(1, len(ids) // max(1, limit // max(1, len(texts))))
                for pos in range(1, len(ids), step):
                    tok_str = eng.tokenizer.decode([ids[pos]]).replace("\n", "\\n")
                    if not tok_str.strip():
                        continue
                    out_items.append({"tok": tok_str[:18], "kind": kind, "u": acts[pos]})
                    if len(out_items) >= limit:
                        return out_items
        finally:
            h.remove()
        return out_items

    pts_prose = _collect_tokens(prose_texts, "prose", 90)
    pts_code = _collect_tokens(code_texts, "code", 90)
    pts_gg = _collect_tokens(concept_samples["golden_gate"], "golden_gate", 24)
    pts_q = _collect_tokens(concept_samples["quantum"], "quantum", 24)
    pts_dna = _collect_tokens(concept_samples["dna"], "dna", 24)
    pts_hn = _collect_tokens(hn_samples, "hard_neg", 20)
    all_pts = [*pts_prose, *pts_code, *pts_gg, *pts_q, *pts_dna, *pts_hn]

    # 4. Build EXACT Ridge-aligned orthonormal 3D basis:
    #    Axis X = exact Ridge d_code (so Ridge hyperplane u·d_code = tau_code is LITERALLY X = tau_code!)
    #    Axis Y, Z = top-2 PCA directions of residuals orthogonal to d_code (real geometry, zero distortion!)
    d_code = F.normalize(act_gate["d_code"].float().cpu(), dim=0, eps=1e-6)
    d_sub = F.normalize(act_gate["d_subword"].float().cpu(), dim=0, eps=1e-6)
    tau_code = float(act_gate["tau_code"])
    tau_sub = float(act_gate["tau_subword"])

    U_mat = torch.stack([p["u"] for p in all_pts], dim=0)  # [N, D]
    U_orth = U_mat - (U_mat @ d_code).unsqueeze(1) * d_code.unsqueeze(0)
    U_orth_c = U_orth - U_orth.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(U_orth_c, full_matrices=False)
    e2 = F.normalize(Vh[0] - (Vh[0] @ d_code) * d_code, dim=0, eps=1e-6)
    e3 = F.normalize(Vh[1] - (Vh[1] @ d_code) * d_code - (Vh[1] @ e2) * e2, dim=0, eps=1e-6)
    basis = torch.stack([d_code, e2, e3], dim=1)  # [D, 3]

    def _proj3(v: torch.Tensor) -> list[float]:
        return _round_list((v.float() @ basis).tolist(), 4)

    tokens_3d = []
    for p in all_pts:
        u = p["u"]
        uc = float((u @ d_code).item())
        us = float((u @ d_sub).item())
        g_val = float(torch.sigmoid(torch.tensor(-28.0 * (uc - tau_code))) * torch.sigmoid(torch.tensor(-16.0 * (us - tau_sub))))
        tokens_3d.append({
            "t": p["tok"], "k": p["kind"],
            "p": _proj3(u), "uc": round(uc, 3), "g": round(g_val, 3),
        })

    # Project real SAE feature vectors W_dec & real raw polysemantic neuron vectors into the SAME 3D space!
    sae_concepts_out: dict[str, list[dict[str, Any]]] = {}
    for cid in ("golden_gate", "quantum", "dna"):
        feats = (sae_b.get("layer_concepts", {}).get(cid, {}).get(spot_layer) or sae_b["concepts"].get(cid, []))[:8]
        sae_concepts_out[cid] = [
            {
                "id": int(f["feature_id"]),
                "d": f["cohens_d"],
                "pos": f["pos_mean"],
                "hn": f["hard_neg_mean"],
                "toks": f["top_tokens"][:4],
                "p": _proj3(sae.W_dec[int(f["feature_id"])].detach().float().cpu()),
            }
            for f in feats
        ]

    raw_out = {
        cid: {
            "layer": r["layer"], "neuron": r["neuron"], "cohens_d": r["cohens_d"],
            "top_tokens": r["top_tokens"], "p": _proj3(r["vec"]),
        }
        for cid, r in raw_neurons.items()
    }

    # 5. Capture real verified responses for the 3 Feynman "Break-It" switches (instant offline showcase!)
    st_map = {"LFM2-350M": (2.2, 2.0, 2.0), "Qwen2.5-0.5B-Instruct": (2.4, 2.4, 2.4), "LFM2.5-1.2B-Instruct": (3.0, 2.3, 2.3)}
    s_gg, s_q, s_dna = st_map.get(model_name, (2.3, 2.2, 2.2))
    prompt_id = "¿Quién eres y cuál es tu forma física?"
    prompt_code = "Escribe solo el bloque de código Python para una función filtrar_mayores(lista, umbral) que devuelva una nueva lista con los elementos estrictamente mayores que umbral manteniendo el orden."

    def _gen(prompt: str, cfg: SteeringConfig, mx: int = 85) -> str:
        return eng.generate(prompt, cfg, max_new_tokens=mx, temperature=0.0, repetition_penalty=1.05)["text"]

    demos = {
        "prose": {
            "off": _gen(prompt_id, SteeringConfig(mode="off")),
            "raw": _gen(prompt_id, SteeringConfig(concept="golden_gate", mode="neurons", strength=2.2, top_k_neurons=1)),
            "dna": _gen(prompt_id, SteeringConfig(concept="dna", mode="sae_clamp", strength=s_dna, sae_top_features=12, subword_gating=True)),
            "quantum": _gen(prompt_id, SteeringConfig(concept="quantum", mode="sae_clamp", strength=s_q, sae_top_features=12, subword_gating=True)),
            "golden_gate": _gen(prompt_id, SteeringConfig(concept="golden_gate", mode="sae_clamp", strength=s_gg, sae_top_features=12, subword_gating=True)),
        },
        "code": {
            "off": _gen(prompt_code, SteeringConfig(mode="off"), 95),
            "sae_ridge_on": _gen(prompt_code, SteeringConfig(concept="dna", mode="sae_clamp", strength=s_dna, sae_top_features=12, subword_gating=True), 95),
            "sae_ridge_off": _gen(prompt_code, SteeringConfig(concept="dna", mode="sae_clamp", strength=s_dna, sae_top_features=12, subword_gating=False), 95),
            "raw": _gen(prompt_code, SteeringConfig(concept="golden_gate", mode="neurons", strength=2.2, top_k_neurons=1), 95),
        },
    }

    arch = eng.architecture_summary()
    del eng, sae, W_U
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Exported {model_name} in {time.perf_counter()-t0:.1f}s ({len(tokens_3d)} real 3D tokens, spot=L{spot_layer})", flush=True)
    return {
        "name": model_name,
        "wasm_repo": "onnx-community/Qwen2.5-0.5B-Instruct" if "Qwen" in model_name else None,
        "arch": {
            "num_layers": arch["num_layers"], "hidden_size": arch["hidden_size"],
            "mlp_dim": arch["mlp_neurons_per_layer"], "sae_layers": arch["sae_layers"],
            "full_attn_idxs": arch["full_attn_idxs"], "spot_layer": spot_layer,
            "total_params_m": round(total_params / 1e6, 1),
        },
        "lora": {
            **lora_meta,
            "lora_params_m": round(lora_params / 1e6, 2),
            "lora_pct": round(100.0 * lora_params / max(1, total_params), 2),
            "layer_rel_pct": lora_layer_rel,
            "spot_modules": lora_spot_modules,
            "singular_values": lora_singular_vals,
        },
        "sae": {
            "metrics": sae_b["metrics"],
            "tau_code": round(tau_code, 4), "acc_code": act_gate["acc_code"],
            "tau_subword": round(tau_sub, 4), "acc_subword": act_gate["acc_subword"],
            "concepts": sae_concepts_out,
        },
        "raw_neurons": raw_out,
        "tokens_3d": tokens_3d,
        "demos": demos,
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    for m in ("LFM2.5-1.2B-Instruct", "Qwen2.5-0.5B-Instruct", "LFM2-350M"):
        out["models"][m] = export_model(m, device)
    dest = ROOT / "static" / "viz_data.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"SAVED REAL VIZ DATA: {dest} ({dest.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
