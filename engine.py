"""Golden Bridge Mechanistic Interpretability & Activation Steering Engine.

Supports LFM2 hybrid blocks (LIV short-conv + GQA) and standard Transformers (Qwen2/Llama/Gemma/Mistral/Phi3)
with 100% neutral system prompt (INV-01) and four activation-hook modes:
- `sae_clamp`: Anthropic-style shared mid-band TopK SAE clamping + closed-form Ridge residual gate (ZERO string hacks).
- `feature_clamp`, `neurons`, `hybrid`: legacy contrastive residual & SwiGLU MLP neuron steering (INV-02).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from concepts import CONCEPTS, NEUTRAL_PASSAGES, SAE_GENERAL_CORPUS
from sae import (
    SAE_VERSION,
    discover_sae_features,
    fit_activation_gate,
    load_sae_bundle,
    sae_clamp_residual,
    save_sae_bundle,
    train_shared_sae,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_data_dir(name: str, env_var: str) -> Path:
    if os.environ.get(env_var):
        return Path(os.environ[env_var])
    local = PROJECT_ROOT / name
    if local.exists():
        return local
    if len(PROJECT_ROOT.parents) >= 3 and (PROJECT_ROOT.parents[2] / "models").exists():
        return PROJECT_ROOT.parents[2] / name
    return local


MODELS_DIR = _resolve_data_dir("models", "GOLDENBRIDGE_MODELS_DIR")
PROBES_DIR = _resolve_data_dir("probes", "GOLDENBRIDGE_PROBES_DIR")
SAES_DIR = _resolve_data_dir("saes", "GOLDENBRIDGE_SAES_DIR")
ADAPTERS_DIR = _resolve_data_dir("adapters", "GOLDENBRIDGE_ADAPTERS_DIR")
PROBE_VERSION = 3

_SUPPORTED_CAUSAL_TYPES = {"lfm2", "qwen2", "qwen3", "llama", "gemma", "gemma2", "gemma3_text", "mistral", "phi3"}


@dataclass
class SteeringConfig:
    concept: str | None = None
    mode: str = "feature_clamp"  # "sae_clamp", "feature_clamp", "hybrid", "neurons", "off"
    strength: float = 1.9
    top_k_neurons: int = 12
    layers: list[int] | None = None
    preserve_norm: bool = True
    secondary_concept: str | None = None
    secondary_strength: float = 0.0
    sae_top_features: int = 16
    subword_gating: bool = True
    ridge_strength: float = 1.0
    ridge_shift: float = 0.0
    prefill_gate: float = 0.65


def _mlp_down_proj(layer: Any) -> Any:
    """Return MLP down-projection for LFM2 (feed_forward.w2) or standard Transformers (mlp.down_proj)."""
    ff, mlp = getattr(layer, "feed_forward", None), getattr(layer, "mlp", None)
    if ff is not None and hasattr(ff, "w2"):
        return ff.w2
    if mlp is not None and hasattr(mlp, "down_proj"):
        return mlp.down_proj
    raise AttributeError(f"Unsupported transformer block MLP layout: {type(layer).__name__}")


def _clean_model_name(model_path: str | Path) -> str:
    s = str(model_path).rstrip("/\\")
    p = Path(s)
    if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
        return p.parent.parent.name.split("--", 2)[-1]
    return p.name if p.exists() else s.split("/")[-1]


def _scan_model_dir(sub: Path, name: str) -> dict[str, Any] | None:
    cfg_path = sub / "config.json"
    if not (sub.is_dir() and cfg_path.exists()):
        return None
    if not any(f.exists() and f.resolve().stat().st_size > 10_000_000 for f in [*sub.glob("*.safetensors"), *sub.glob("*.bin")]):
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mtype = str(cfg.get("model_type", "unknown"))
    if mtype not in _SUPPORTED_CAUSAL_TYPES:
        return None
    attn = cfg.get("full_attn_idxs")
    if attn is None:
        lt = cfg.get("layer_types")
        attn = [i for i, t in enumerate(lt) if "attn" in str(t) or "attention" in str(t)] if isinstance(lt, list) else list(range(int(cfg.get("num_hidden_layers", 0))))
    return {
        "name": name, "path": str(sub), "model_type": mtype,
        "hidden_size": cfg.get("hidden_size"), "num_hidden_layers": cfg.get("num_hidden_layers"),
        "full_attn_idxs": attn or [],
        "has_probes": (PROBES_DIR / f"{name}.pt").exists(),
        "has_sae": (SAES_DIR / f"{name}_mid_sae.pt").exists(),
    }


def list_local_models() -> list[dict[str, Any]]:
    """Return local CausalLM models in goldenbridge/models plus complete HF cache snapshots."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    found, seen = [], set()
    for sub in sorted(MODELS_DIR.iterdir()):
        info = _scan_model_dir(sub, sub.name)
        if info and info["name"] not in seen:
            seen.add(info["name"]); found.append(info)
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub.exists():
        for repo_dir in sorted(hf_hub.glob("models--*")):
            name = repo_dir.name.split("--", 2)[-1]
            snaps = repo_dir / "snapshots"
            if name in seen or not snaps.exists():
                continue
            for snap in sorted(snaps.iterdir()):
                info = _scan_model_dir(snap, name)
                if info:
                    seen.add(name); found.append(info); break
    return found


def resolve_model_path(model_name_or_repo: str) -> str:
    """Resolve a local model name, HF cache snapshot, local path, or HuggingFace repo ID on the fly."""
    for m in list_local_models():
        if m["name"] == model_name_or_repo:
            return m["path"]
    for cand in (MODELS_DIR / model_name_or_repo, Path(model_name_or_repo)):
        if (cand / "config.json").exists():
            return str(cand)
    if "/" in model_name_or_repo and not model_name_or_repo.startswith(("/", ".")):
        return model_name_or_repo
    raise FileNotFoundError(f"Modelo no encontrado localmente ni como repo HF (org/modelo): {model_name_or_repo}")


class GoldenBridgeEngine:
    """CPU/GPU mechanistic interpretability & steering engine (LFM2 + Qwen2/Llama/Gemma)."""

    def __init__(
        self, model_path: str | Path, dtype: str = "float32", num_threads: int | None = None,
        device: str = "cpu", load_code_lora: bool = False,
    ) -> None:
        self.model_path = str(model_path)
        self.model_name = _clean_model_name(model_path)
        self.device = "cuda" if (device == "auto" and torch.cuda.is_available()) else device
        torch.set_num_threads(num_threads or max(1, min(8, (os.cpu_count() or 4) // 2)))
        self.dtype = {"float32": torch.float32, "float16": torch.float16}.get(dtype, torch.bfloat16)

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, dtype=self.dtype, device_map=self.device, use_kernels=False,
        )
        self.lora_loaded = False
        self.adapter_file = ADAPTERS_DIR / f"{self.model_name}_code_lora.pt"
        if load_code_lora and self.adapter_file.exists():
            self._apply_lora_adapter(self.adapter_file)
        self.model.eval()
        self.load_seconds = time.perf_counter() - t0

        cfg = self.model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        raw_attn, raw_lt = getattr(cfg, "full_attn_idxs", None), getattr(cfg, "layer_types", None)
        if raw_attn:
            self.full_attn_idxs = set(raw_attn)
        elif raw_lt:
            self.full_attn_idxs = {i for i, t in enumerate(raw_lt) if "attn" in str(t) or "attention" in str(t)}
        else:
            self.full_attn_idxs = set(range(self.num_layers))
        self.mlp_dim = int(_mlp_down_proj(self.model.model.layers[0]).in_features)
        self.layer_types = ["attn" if i in self.full_attn_idxs else "conv" for i in range(self.num_layers)]

        start_l, end_l = max(2, round(self.num_layers * 0.375)), min(self.num_layers - 3, round(self.num_layers * 0.69))
        self.default_layers = list(range(start_l, end_l + 1))
        # Mid-semantic band (L7, L8, L9, L11 in 16L LFM2), leaving final layers untouched for Spanish spelling.
        self.sae_layers = sorted({
            max(2, round(self.num_layers * 0.4375)), max(3, round(self.num_layers * 0.50)),
            max(4, round(self.num_layers * 0.5625)), min(self.num_layers - 4, round(self.num_layers * 0.6875)),
        })
        self.probes: dict[str, dict[str, Any]] = {}
        self.probe_file = PROBES_DIR / f"{self.model_name}.pt"
        self.sae_file = SAES_DIR / f"{self.model_name}_mid_sae.pt"
        self.sae_bundle: dict[str, Any] | None = None

    @torch.no_grad()
    def _apply_lora_adapter(self, path: Path) -> None:
        """Merge a saved pure-PyTorch LoRA adapter (W += (alpha/r) * B @ A) into weights."""
        data = torch.load(path, map_location="cpu", weights_only=False)
        mods, scale = dict(self.model.named_modules()), float(data.get("alpha", 16.0)) / float(data.get("rank", 8))
        for name, (A, B) in data.get("deltas", {}).items():
            if name in mods and hasattr(mods[name], "weight"):
                w = mods[name].weight.data
                w.add_((scale * (B.float() @ A.float())).to(device=w.device, dtype=w.dtype))
        self.lora_loaded = True

    def architecture_summary(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name, "dtype": str(self.dtype).replace("torch.", ""), "device": self.device,
            "load_seconds": round(self.load_seconds, 2), "num_layers": self.num_layers,
            "hidden_size": self.hidden_size, "mlp_neurons_per_layer": self.mlp_dim,
            "total_mlp_neurons": self.num_layers * self.mlp_dim, "layer_types": self.layer_types,
            "full_attn_idxs": sorted(self.full_attn_idxs), "default_steering_layers": self.default_layers,
            "sae_layers": self.sae_layers, "sae_ready": self.sae_bundle is not None or self.sae_file.exists(),
        }

    # ------------------------------------------------------------------
    # 1A. LEGACY CONTRASTIVE PROBING (NEURONS + RESIDUAL DIRECTIONS)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _collect_activations(self, texts: list[str]) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        res = [[] for _ in range(self.num_layers)]
        mmax = [[] for _ in range(self.num_layers)]
        mmean = [[] for _ in range(self.num_layers)]
        cur_r, cur_mx, cur_mn = [None] * self.num_layers, [None] * self.num_layers, [None] * self.num_layers
        handles = []
        for idx, layer in enumerate(self.model.model.layers):
            handles.append(layer.register_forward_hook(
                lambda _m, _i, out, li=idx: cur_r.__setitem__(li, ((out[0] if isinstance(out, tuple) else out)[0, 1:] if (out[0] if isinstance(out, tuple) else out).shape[1] > 3 else (out[0] if isinstance(out, tuple) else out)[0]).float().mean(0).cpu())
            ))
            def _mk_mlp(li: int):
                def pre(_m, inp):
                    a = inp[0]
                    s = (a[0, 1:] if a.shape[1] > 3 else a[0]).float()
                    cur_mx[li], cur_mn[li] = s.max(0).values.cpu(), s.mean(0).cpu()
                return pre
            handles.append(_mlp_down_proj(layer).register_forward_pre_hook(_mk_mlp(idx)))
        try:
            for text in texts:
                enc = {k: v.to(self.device) for k, v in self.tokenizer(text, return_tensors="pt", truncation=True, max_length=160).items()}
                self.model(**enc, use_cache=False)
                for li in range(self.num_layers):
                    res[li].append(cur_r[li]); mmax[li].append(cur_mx[li]); mmean[li].append(cur_mn[li])
        finally:
            for h in handles:
                h.remove()
        return [torch.stack(x) for x in res], [torch.stack(x) for x in mmax], [torch.stack(x) for x in mmean]

    def discover_concepts(self, concept_ids: list[str] | None = None, force: bool = False, progress_cb=None) -> dict[str, dict[str, Any]]:
        """Discover monosemantic SwiGLU neurons and contrastive residual directions."""
        PROBES_DIR.mkdir(parents=True, exist_ok=True)
        if not force and self.probe_file.exists():
            saved = torch.load(self.probe_file, map_location="cpu", weights_only=False)
            if saved.get("model_name") == self.model_name and saved.get("version") == PROBE_VERSION:
                self.probes = saved["concepts"]
                if all(cid in self.probes for cid in (concept_ids or list(CONCEPTS.keys()))):
                    return self.probes

        neg_cache: dict[tuple[str, ...], Any] = {}
        for cid in (concept_ids or list(CONCEPTS.keys())):
            if not force and cid in self.probes:
                continue
            spec = CONCEPTS[cid]
            if progress_cb:
                progress_cb(f"Sondeando neuronas para '{spec.name}' ({len(spec.positive)} pos / {len(spec.negative)} neg)...")
            t0 = time.perf_counter()
            pos_res, pos_mx, pos_mn = self._collect_activations(spec.positive)
            nk = tuple(spec.negative)
            if nk not in neg_cache:
                neg_cache[nk] = self._collect_activations(spec.negative)
            neg_res, neg_mx, neg_mn = neg_cache[nk]

            dirs, n_means, p_means, p_p95s, snrs, layer_top, all_n = [], [], [], [], [], [], []
            for li in range(self.num_layers):
                p_r, n_r = pos_res[li], neg_res[li]
                u_dir = F.normalize(p_r.mean(0) - n_r.mean(0), dim=0, eps=1e-6)
                pp, np_ = p_r @ u_dir, n_r @ u_dir
                pm, nm = float(pp.mean()), float(np_.mean())
                snr = (pm - nm) / math.sqrt(0.5 * (float(pp.var()) + float(np_.var())) + 1e-6)
                dirs.append(u_dir); n_means.append(nm); p_means.append(pm); p_p95s.append(float(torch.quantile(pp, 0.95))); snrs.append(round(snr, 3))

                p_pk, n_pk = pos_mx[li], neg_mx[li]
                pm_pk, nm_pk = p_pk.mean(0), n_pk.mean(0)
                delta = pm_pk - nm_pk
                cd = delta / torch.sqrt(0.5 * (p_pk.var(0) + n_pk.var(0)) + 1e-4)
                valid = (pm_pk > 0.12) & (delta > 0.05) & (pm_pk > nm_pk * 1.25)
                bonus = (pos_mn[li].mean(0) > neg_mn[li].mean(0)).float() * 0.25 + 0.75
                vals, idxs = torch.topk(torch.where(valid, cd * bonus, torch.zeros_like(cd)), k=min(128, self.mlp_dim))
                p90 = torch.quantile(p_pk, 0.90, dim=0)
                l_n = []
                for rank_i, (val, ni_t) in enumerate(zip(vals.tolist(), idxs.tolist())):
                    if val <= 0.0:
                        break
                    info = {
                        "layer": li, "neuron": ni_t, "layer_type": self.layer_types[li],
                        "cohens_d": round(float(cd[ni_t]), 3), "pos_peak_mean": round(float(pm_pk[ni_t]), 4),
                        "neg_peak_mean": round(float(nm_pk[ni_t]), 4), "pos_peak_p90": round(float(p90[ni_t]), 4), "polarity": 1,
                    }
                    l_n.append(info)
                    if rank_i < 16:
                        all_n.append(info)
                layer_top.append(l_n)

            all_n.sort(key=lambda x: x["cohens_d"], reverse=True)
            best_layers = sorted(sorted(self.default_layers, key=lambda l: snrs[l], reverse=True)[: min(4, len(self.default_layers))])
            self.probes[cid] = {
                "id": cid, "name": spec.name, "emoji": spec.emoji, "description": spec.description, "accent_color": spec.accent_color,
                "directions": torch.stack(dirs), "neg_proj_means": n_means, "pos_proj_means": p_means, "pos_proj_p95s": p_p95s,
                "layer_snrs": snrs, "best_layers": best_layers, "layer_top_neurons": layer_top,
                "top_global_neurons": all_n[:40], "probe_seconds": round(time.perf_counter() - t0, 2),
            }

        torch.save({"version": PROBE_VERSION, "model_name": self.model_name, "architecture": self.architecture_summary(), "concepts": self.probes}, self.probe_file)
        return self.probes

    def get_concept_report(self, concept_id: str) -> dict[str, Any]:
        p = self.probes[concept_id]
        return {k: p[k] for k in ("id", "name", "emoji", "description", "accent_color", "layer_snrs", "best_layers", "probe_seconds")} | {
            "layer_types": self.layer_types, "top_global_neurons": p["top_global_neurons"][:20],
        }

    # ------------------------------------------------------------------
    # 1B. ANTHROPIC-STYLE SHARED MID-BAND TopK SAE + RIDGE RESIDUAL GATE
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _collect_multi_layer_tokens(self, texts: list[str], layers: list[int]) -> tuple[dict[int, list[torch.Tensor]], dict[int, list[torch.Tensor]]]:
        """Collect per-token residual activations [T, D] and continuation-subword masks (training only)."""
        per_layer = {li: [] for li in layers}
        sub_masks = {li: [] for li in layers}
        cur: dict[int, torch.Tensor] = {}
        handles = [self.model.model.layers[li].register_forward_hook(
            lambda _m, _i, out, ci=li: cur.__setitem__(ci, ((out[0] if isinstance(out, tuple) else out)[0, 1:] if (out[0] if isinstance(out, tuple) else out).shape[1] > 3 else (out[0] if isinstance(out, tuple) else out)[0]).float().cpu())
        ) for li in layers]
        try:
            for text in texts:
                cur.clear()
                enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=160)
                ids = enc["input_ids"][0].tolist()
                tok_s = [self.tokenizer.decode([tid]) for tid in ids]
                start_i = 1 if len(ids) > 3 else 0
                mask_t = torch.tensor([bool(p + 1 < len(tok_s) and tok_s[p + 1] and not tok_s[p + 1][0].isspace() and tok_s[p + 1].strip().isalpha()) for p in range(start_i, len(ids))], dtype=torch.bool)
                self.model(**{k: v.to(self.device) for k, v in enc.items()}, use_cache=False)
                for li in layers:
                    per_layer[li].append(cur[li])
                    sub_masks[li].append(mask_t[: cur[li].shape[0]])
        finally:
            for h in handles:
                h.remove()
        return per_layer, sub_masks

    def discover_sae(self, force: bool = False, expansion: int = 2, k: int = 16, epochs: int = 20, progress_cb=None) -> dict[str, Any]:
        """Train or load one reproducible shared TopK SAE + closed-form Ridge residual gates."""
        if not force:
            loaded = self.sae_bundle if self.sae_bundle is not None else load_sae_bundle(self.sae_file, self.model_name, self.sae_layers)
            if loaded is not None:
                missing = [cid for cid in CONCEPTS if cid not in loaded.get("concepts", {})]
                if missing:
                    sae = loaded["sae"]
                    extra_texts = list(dict.fromkeys([
                        *NEUTRAL_PASSAGES, *SAE_GENERAL_CORPUS,
                        *(t for cid in missing for t in (*CONCEPTS[cid].positive, *CONCEPTS[cid].hard_negatives)),
                    ]))
                    per_layer_acts, _ = self._collect_multi_layer_tokens(extra_texts, self.sae_layers)
                    W_U = self.model.get_output_embeddings().weight.detach().float().cpu()
                    final_norm = getattr(self.model.model, "embedding_norm", None) or getattr(self.model.model, "norm", None)
                    idx_map = {t: i for i, t in enumerate(extra_texts)}
                    neu_idxs = [idx_map[t] for t in (*NEUTRAL_PASSAGES, *SAE_GENERAL_CORPUS)]
                    loaded.setdefault("layer_concepts", {})
                    for cid in missing:
                        spec = CONCEPTS[cid]
                        pos_i, hn_i = [idx_map[t] for t in spec.positive], [idx_map[t] for t in spec.hard_negatives]
                        loaded["layer_concepts"][cid] = {
                            li: discover_sae_features(sae, [per_layer_acts[li][i] for i in pos_i], [per_layer_acts[li][i] for i in hn_i], [per_layer_acts[li][i] for i in neu_idxs], W_U, self.tokenizer, spec.keywords, final_norm, top_n=16)
                            for li in self.sae_layers
                        }
                        loaded["concepts"][cid] = discover_sae_features(
                            sae,
                            [per_layer_acts[li][i] for li in self.sae_layers for i in pos_i],
                            [per_layer_acts[li][i] for li in self.sae_layers for i in hn_i],
                            [per_layer_acts[li][i] for li in self.sae_layers for i in neu_idxs],
                            W_U, self.tokenizer, spec.keywords, final_norm, top_n=16,
                        )
                    to_save = {k2: v2 for k2, v2 in loaded.items() if k2 != "sae"}
                    save_sae_bundle(self.sae_file, to_save)
                self.sae_bundle = loaded
                return loaded

        unique_texts = list(dict.fromkeys([
            *NEUTRAL_PASSAGES, *SAE_GENERAL_CORPUS,
            *(t for spec in CONCEPTS.values() for t in (*spec.positive, *spec.hard_negatives)),
        ]))
        if progress_cb:
            progress_cb(f"Recolectando activaciones {self.sae_layers} ({len(unique_texts)} pasajes) para TopK SAE...")
        per_layer_acts, sub_masks = self._collect_multi_layer_tokens(unique_texts, self.sae_layers)
        all_tokens = torch.cat([t for li in self.sae_layers for t in per_layer_acts[li]])
        if progress_cb:
            progress_cb(f"Entrenando TopK SAE compartido {expansion}x (k={k}) sobre {all_tokens.shape[0]} tokens...")
        sae, metrics = train_shared_sae(all_tokens, expansion=expansion, k=k, epochs=epochs)

        W_U = self.model.get_output_embeddings().weight.detach().float().cpu()
        final_norm = getattr(self.model.model, "embedding_norm", None) or getattr(self.model.model, "norm", None)
        idx_map = {t: i for i, t in enumerate(unique_texts)}
        neu_idxs = [idx_map[t] for t in (*NEUTRAL_PASSAGES, *SAE_GENERAL_CORPUS)]
        prose_idxs = [idx_map[t] for t in NEUTRAL_PASSAGES] + [idx_map[t] for t in SAE_GENERAL_CORPUS if "```" not in t]
        code_idxs = [idx_map[t] for t in SAE_GENERAL_CORPUS if "```" in t]

        act_gates = {}
        for li in self.sae_layers:
            prose_u = F.normalize(torch.cat([per_layer_acts[li][i] for i in prose_idxs]), dim=-1, eps=1e-6)
            code_u = F.normalize(torch.cat([per_layer_acts[li][i] for i in code_idxs]), dim=-1, eps=1e-6)
            m_all = torch.cat([sub_masks[li][i] for i in prose_idxs])
            act_gates[li] = fit_activation_gate(code_u, prose_u, prose_u[m_all], prose_u[~m_all])

        concept_features, concept_layer_features = {}, {}
        for cid, spec in CONCEPTS.items():
            pos_i, hn_i = [idx_map[t] for t in spec.positive], [idx_map[t] for t in spec.hard_negatives]
            concept_layer_features[cid] = {
                li: discover_sae_features(sae, [per_layer_acts[li][i] for i in pos_i], [per_layer_acts[li][i] for i in hn_i], [per_layer_acts[li][i] for i in neu_idxs], W_U, self.tokenizer, spec.keywords, final_norm, top_n=16)
                for li in self.sae_layers
            }
            concept_features[cid] = discover_sae_features(
                sae,
                [per_layer_acts[li][i] for li in self.sae_layers for i in pos_i],
                [per_layer_acts[li][i] for li in self.sae_layers for i in hn_i],
                [per_layer_acts[li][i] for li in self.sae_layers for i in neu_idxs],
                W_U, self.tokenizer, spec.keywords, final_norm, top_n=16,
            )

        payload = {
            "version": SAE_VERSION, "model_name": self.model_name, "layers": self.sae_layers, "metrics": metrics,
            "concepts": concept_features, "layer_concepts": concept_layer_features, "act_gates": act_gates, "state_dict": sae.state_dict(),
        }
        save_sae_bundle(self.sae_file, payload)
        payload["sae"] = sae
        self.sae_bundle = payload
        return payload

    def get_sae_report(self, concept_id: str) -> dict[str, Any] | None:
        if self.sae_bundle is None and self.sae_file.exists():
            self.discover_sae()
        if self.sae_bundle is None:
            return None
        return {"layers": self.sae_bundle["layers"], "metrics": self.sae_bundle["metrics"], "features": self.sae_bundle["concepts"].get(concept_id, [])}

    # ------------------------------------------------------------------
    # 2. GOLDEN BRIDGE HOOKS & STEERED GENERATION
    # ------------------------------------------------------------------
    def _build_steering_hooks(self, cfg: SteeringConfig, telemetry: dict[str, Any]) -> list[Any]:
        handles, active = [], []
        valid_cids = CONCEPTS if cfg.mode == "sae_clamp" else self.probes
        if cfg.mode != "off" and cfg.concept in valid_cids and cfg.strength > 0:
            active.append((cfg.concept, float(cfg.strength)))
        if cfg.mode != "off" and cfg.secondary_concept in valid_cids and cfg.secondary_strength > 0 and cfg.secondary_concept != cfg.concept:
            active.append((cfg.secondary_concept, float(cfg.secondary_strength)))

        watch_cid = cfg.concept if (cfg.concept and cfg.concept in self.probes) else None
        if watch_cid or (cfg.mode == "sae_clamp" and active):
            telemetry.update({
                "watched_concept": watch_cid or active[0][0],
                "layer_proj_before": [[] for _ in range(self.num_layers)],
                "layer_proj_after": [[] for _ in range(self.num_layers)],
                "clamped_neurons": [], "clamped_sae_features": [],
            })

        # Shared mid-band TopK SAE clamping (100% pure activation-space Ridge gate, ZERO string hacks, INV-03).
        if cfg.mode == "sae_clamp" and active:
            bundle = self.discover_sae()
            sae = bundle["sae"]
            top_k_f = max(1, min(16, int(cfg.sae_top_features)))
            act_gates = bundle.get("act_gates", {}) if cfg.subword_gating else {}
            seen_tele: set[int] = set()
            for li in (cfg.layers or list(bundle["layers"])):
                if not (0 <= li < self.num_layers):
                    continue
                feat_ids, targets = [], []
                for cid, strength in active:
                    feats = (bundle.get("layer_concepts", {}).get(cid, {}).get(li) or bundle["concepts"].get(cid, []))[:top_k_f]
                    if not feats:
                        continue
                    raw_w = [max(1e-4, float(f.get("omp_weight", f.get("cos_clean", 0.2)))) for f in feats]
                    f_ids = [int(f["feature_id"]) for f in feats]
                    combo_norm = float((torch.tensor(raw_w).unsqueeze(1) * sae.W_dec[f_ids].detach().float().cpu()).sum(0).norm().item())
                    scale = (strength * 0.122) / max(combo_norm, 1e-6)
                    for f, w in zip(feats, raw_w):
                        fid = int(f["feature_id"])
                        if fid not in feat_ids:
                            feat_ids.append(fid); targets.append(w * scale)
                        if cid == watch_cid and fid not in seen_tele:
                            seen_tele.add(fid); telemetry["clamped_sae_features"].append(f)
                if not feat_ids:
                    continue
                wv = self.probes[watch_cid]["directions"][li].to(device=self.device, dtype=self.dtype) if (watch_cid and watch_cid in self.probes) else None
                ag = act_gates.get(li)

                def _mk_sae(layer_idx=li, fids=feat_ids, tgts=targets, watch_v=wv, layer_ag=ag):
                    def hook(_m, _i, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        if watch_v is not None:
                            telemetry["layer_proj_before"][layer_idx].append(float((h[0, -1] @ watch_v).float()))
                        is_pre = h.shape[1] > 1
                        h_new = h.clone()
                        st, _ = sae_clamp_residual(h_new[:, -1:, :] if is_pre else h_new, sae, fids, tgts, gate=(cfg.prefill_gate if is_pre else 1.0), preserve_norm=cfg.preserve_norm, act_gate=layer_ag, ridge_strength=cfg.ridge_strength, ridge_shift=cfg.ridge_shift)
                        if is_pre:
                            h_new[:, -1:, :] = st
                        else:
                            h_new = st
                        if watch_v is not None:
                            telemetry["layer_proj_after"][layer_idx].append(float((h_new[0, -1] @ watch_v).float()))
                        return (h_new,) + out[1:] if is_t else h_new
                    return hook
                handles.append(self.model.model.layers[li].register_forward_hook(_mk_sae()))
            return handles

        # Legacy modes: feature_clamp / neurons / hybrid (INV-02).
        res_specs: dict[int, list[tuple[torch.Tensor, float, float]]] = {}
        mlp_specs: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for cid, strength in active:
            probe = self.probes[cid]
            if cfg.mode in ("feature_clamp", "hybrid"):
                eff = strength * (0.90 if cfg.mode == "hybrid" else 1.0)
                for li in (cfg.layers or probe["best_layers"]):
                    if 0 <= li < self.num_layers:
                        nm = probe["neg_proj_means"][li]
                        tp = nm + eff * max(0.05, probe["pos_proj_means"][li] - nm)
                        res_specs.setdefault(li, []).append((probe["directions"][li].to(device=self.device, dtype=self.dtype), tp, nm))
            if cfg.mode in ("neurons", "hybrid"):
                allowed = set(cfg.layers) if cfg.layers else set(range(max(3, self.num_layers // 4), max(4, self.num_layers - 4)))
                cands = sorted([n for li in sorted(allowed) for n in probe["layer_top_neurons"][li][:12]], key=lambda x: x["cohens_d"], reverse=True)
                selected = cands[: max(1, min(32, cfg.top_k_neurons))]
                by_l: dict[int, list[dict[str, Any]]] = {}
                for n in selected:
                    by_l.setdefault(n["layer"], []).append(n)
                n_scale = strength * (0.65 if cfg.mode == "neurons" else 0.38)
                for li, top_n in by_l.items():
                    mlp_specs.setdefault(li, []).append((
                        torch.tensor([n["neuron"] for n in top_n], dtype=torch.long, device=self.device),
                        torch.tensor([min(2.2, n["pos_peak_p90"] * n_scale) for n in top_n], dtype=self.dtype, device=self.device),
                    ))
                if cid == watch_cid:
                    telemetry["clamped_neurons"].extend({k: n[k] for k in ("layer", "neuron", "layer_type", "cohens_d", "pos_peak_mean", "neg_peak_mean")} for n in selected[:24])

        act_gates = (self.sae_bundle or {}).get("act_gates", {}) if cfg.subword_gating else {}
        for li, layer in enumerate(self.model.model.layers):
            wv = self.probes[watch_cid]["directions"][li].to(device=self.device, dtype=self.dtype) if watch_cid else None
            ag = act_gates.get(li) if act_gates else None
            if wv is not None or li in res_specs:
                def _mk_res(layer_idx=li, specs=res_specs.get(li, []), watch_v=wv, layer_ag=ag):
                    def hook(_m, _i, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        if watch_v is not None:
                            telemetry["layer_proj_before"][layer_idx].append(float((h[0, -1] @ watch_v).float()))
                        if specs:
                            h_new = h.clone()
                            is_pre = h_new.shape[1] > 1
                            sl = h_new[:, -1:, :] if is_pre else h_new
                            onorm = sl.norm(dim=-1, keepdim=True)
                            g_eff = None
                            if layer_ag is not None:
                                u = sl.float() / onorm.float().clamp(min=1e-6)
                                d_c = layer_ag["d_code"].to(device=sl.device, dtype=torch.float32)
                                d_s = layer_ag["d_subword"].to(device=sl.device, dtype=torch.float32)
                                r = max(0.0, min(1.0, float(cfg.ridge_strength)))
                                g_c = torch.sigmoid(-28.0 * ((u @ d_c) - (float(layer_ag["tau_code"]) + float(cfg.ridge_shift))))
                                g_s = torch.sigmoid(-16.0 * ((u @ d_s) - float(layer_ag["tau_subword"])))
                                g_eff = (((1.0 - r) + r * g_c) * g_s).unsqueeze(-1).to(dtype=sl.dtype)
                            for vec, tp, nm in specs:
                                eff_tp = (nm + cfg.prefill_gate * (tp - nm)) if is_pre else tp
                                step = torch.clamp(eff_tp - (sl @ vec).unsqueeze(-1), min=0.0) * vec
                                sl = sl + (step * g_eff if g_eff is not None else step)
                            if cfg.preserve_norm:
                                sl = sl * (onorm / (sl.norm(dim=-1, keepdim=True) + 1e-6))
                            if is_pre:
                                h_new[:, -1:, :] = sl
                            else:
                                h_new = sl
                            h = h_new
                        if watch_v is not None:
                            telemetry["layer_proj_after"][layer_idx].append(float((h[0, -1] @ watch_v).float()))
                        return (h,) + out[1:] if is_t else h
                    return hook
                handles.append(layer.register_forward_hook(_mk_res()))
            if li in mlp_specs:
                def _mk_mlp(specs=mlp_specs[li]):
                    def pre(_m, inp):
                        a = inp[0].clone()
                        for idxs, tgts in specs:
                            if a.shape[1] > 1:
                                a[:, -1:, idxs] = torch.maximum(a[:, -1:, idxs], tgts * 0.6)
                            else:
                                a[:, :, idxs] = torch.maximum(a[:, :, idxs], tgts)
                        return (a,) + inp[1:]
                    return pre
                handles.append(_mlp_down_proj(layer).register_forward_pre_hook(_mk_mlp()))
        return handles

    @torch.no_grad()
    def generate(
        self, prompt: str, steering: SteeringConfig | None = None, max_new_tokens: int = 160,
        temperature: float = 0.5, top_p: float = 0.9, repetition_penalty: float = 1.15,
        system_prompt: str = "Eres un asistente útil y conversacional. Responde siempre en español claro y natural.",
    ) -> dict[str, Any]:
        """Generate a response with optional mechanistic steering hooks (100% neutral system prompt)."""
        cfg = steering or SteeringConfig(mode="off")
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        inputs = {k: v.to(self.device) for k, v in self.tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").items()}
        prompt_len = int(inputs["input_ids"].shape[1])
        telemetry: dict[str, Any] = {}
        handles = self._build_steering_hooks(cfg, telemetry)
        t0 = time.perf_counter()
        try:
            kw: dict[str, Any] = {"max_new_tokens": max_new_tokens, "repetition_penalty": repetition_penalty, "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id}
            kw.update({"do_sample": True, "temperature": temperature, "top_p": top_p} if (temperature and temperature > 0) else {"do_sample": False})
            out = self.model.generate(**inputs, **kw)
        finally:
            for h in handles:
                h.remove()

        dt = max(1e-4, time.perf_counter() - t0)
        gen_ids = out[0][prompt_len:]
        num_tokens = int(gen_ids.numel())
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        layer_profile = [
            {
                "layer": li, "type": self.layer_types[li],
                "before": round(sum(b) / len(b), 3) if (b := telemetry["layer_proj_before"][li]) else 0.0,
                "after": round(sum(a) / len(a), 3) if (a := telemetry["layer_proj_after"][li]) else 0.0,
            }
            for li in range(self.num_layers)
        ] if "layer_proj_before" in telemetry else []
        hits = [kw for kw in CONCEPTS[cfg.concept].keywords if kw in text.lower()] if (cfg.concept and cfg.concept in CONCEPTS) else []
        return {
            "text": text, "prompt": prompt, "system_prompt_used": system_prompt, "model": self.model_name,
            "steering": asdict(cfg), "tokens_generated": num_tokens, "seconds": round(dt, 2),
            "tokens_per_sec": round(num_tokens / dt, 1), "concept_keyword_hits": hits,
            "layer_profile": layer_profile,
            "clamped_neurons": telemetry.get("clamped_neurons", [])[:24],
            "clamped_sae_features": telemetry.get("clamped_sae_features", [])[:12],
        }
