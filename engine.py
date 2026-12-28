"""Golden Bridge Mechanistic Interpretability & Activation Steering Engine for LiquidAI LFM2.

Implements real PyTorch forward-hook interventions on LiquidAI LFM2 / LFM2.5 models on CPU:
1. Neuron Probing (Peak-Token Selectivity): scans all SwiGLU MLP neurons (input to
   `feed_forward.w2`) across every hybrid layer (LIV short-conv + GQA attention) using
   per-passage peak activations to find genuine monosemantic concept neurons.
2. Residual Feature Direction Extraction: extracts normalized contrastive concept
   directions and natural projection statistics per layer in the residual stream.
3. Three True Mechanistic Steering Modes (ZERO system-prompt manipulation):
   - `feature_clamp`: Anthropic Golden-Gate-style norm-preserving feature clamping in
     mid-semantic residual layers.
   - `neurons`: Direct clamping of top-K individual selective SwiGLU MLP neurons to
     multiples of their true natural peak firing amplitude.
   - `hybrid`: Combines individual MLP neuron clamping + residual feature clamping.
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from concepts import CONCEPTS, NEUTRAL_PASSAGES, SAE_GENERAL_CORPUS, ConceptSpec
from sae import (
    SAE_VERSION,
    discover_sae_features,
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

_MATH_OPS = {"+", "-", "*", "/", "%", "==", "!=", "<", ">", "<=", ">=", "="}
_SHORT_SAFE = {"a", "y", "o", "e", "u", "el", "la", "de", "en", "es", "un", "al", "lo", "se", "su", "si", "sí", "no", "con", "por", "sin", "son", "del", "los", "las", "una", "uno", "que"}


def _is_code_prompt(prompt: str) -> bool:
    low = prompt.lower()
    return any(k in low for k in ("python", "función ", "funcion ", "def ", "código", "codigo", "algoritmo", "bucle"))


_NON_SPANISH_ENDINGS = set("bcfghjkmpqtvwx")


def _is_midword_spanish_stem(raw_tok: str) -> bool:
    """Detect incomplete Spanish BPE subwords so steering never corrupts mid-word morphology."""
    if not raw_tok:
        return False
    s = raw_tok.strip()
    if not s or not s.isalpha():
        return False
    # Piece 2+ of a split BPE word has no leading whitespace/newline
    if not raw_tok[0].isspace():
        return True
    low = s.lower()
    if len(low) <= 3 and low not in _SHORT_SAFE:
        return True
    if len(low) >= 2 and low[-1] in _NON_SPANISH_ENDINGS:
        return True
    return False


def _compute_token_gate(recent_tokens: list[str], is_code_prompt: bool = False) -> float:
    """Protect Python syntax, arithmetic, and incomplete Spanish BPE stems."""
    if is_code_prompt:
        text_so_far = "".join(recent_tokens)
        cur_line = text_so_far.rsplit("\n", 1)[-1]
        return 0.35 if "#" in cur_line else 0.0
    if not recent_tokens:
        return 1.0
    text_so_far = "".join(recent_tokens)
    in_fenced = (text_so_far.count("```") % 2) == 1
    in_raw_py = ("def " in text_so_far) and ("\n\n" not in text_so_far.split("def ", 1)[-1])
    if in_fenced or in_raw_py:
        cur_line = text_so_far.rsplit("\n", 1)[-1]
        return 0.45 if "#" in cur_line else 0.0
    for tok in recent_tokens[-6:]:
        s = tok.strip()
        if any(ch.isdigit() for ch in s) or s in _MATH_OPS or s.lower() in ("suma", "más"):
            return 0.0
    if _is_midword_spanish_stem(recent_tokens[-1]):
        return 0.0
    return 1.0


@dataclass
class NeuronInfo:
    layer: int
    neuron: int
    layer_type: str  # "conv" or "attn"
    cohens_d: float
    pos_peak_mean: float
    neg_peak_mean: float
    pos_peak_p90: float
    polarity: int  # +1 or -1


@dataclass
class SteeringConfig:
    concept: str | None = None  # "quantum", "quarks", "dna", "golden_gate", or None
    mode: str = "feature_clamp"  # "sae_clamp", "feature_clamp", "hybrid", "neurons", "off"
    strength: float = 1.9  # Calibrated multiplier over natural concept activation
    top_k_neurons: int = 12  # Number of global champion MLP neurons to clamp (in neurons/hybrid)
    layers: list[int] | None = None  # None = auto-selected optimal mid-semantic layers
    preserve_norm: bool = True
    # Optional secondary concept for blending (e.g., quantum + dna)
    secondary_concept: str | None = None
    secondary_strength: float = 0.0
    # Anthropic shared mid-band SAE options
    sae_top_features: int = 16
    subword_gating: bool = True


_SUPPORTED_CAUSAL_TYPES = {"lfm2", "qwen2", "qwen3", "llama", "gemma", "gemma2", "gemma3_text", "mistral", "phi3"}


def _mlp_down_proj(layer: Any) -> Any:
    """Return MLP down-projection module for both LFM2 (feed_forward.w2) and standard Transformers (mlp.down_proj)."""
    ff = getattr(layer, "feed_forward", None)
    if ff is not None and hasattr(ff, "w2"):
        return ff.w2
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "down_proj"):
        return mlp.down_proj
    raise AttributeError(f"Unsupported transformer block MLP layout: {type(layer).__name__}")


def _clean_model_name(model_path: str | Path) -> str:
    s = str(model_path).rstrip("/\\")
    p = Path(s)
    if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
        parts = p.parent.parent.name.split("--", 2)
        return parts[-1]
    return p.name if p.exists() else s.split("/")[-1]


def _scan_model_dir(sub: Path, name: str) -> dict[str, Any] | None:
    cfg_path = sub / "config.json"
    if not (sub.is_dir() and cfg_path.exists()):
        return None
    has_weights = any(f.exists() and f.resolve().stat().st_size > 10_000_000 for f in [*sub.glob("*.safetensors"), *sub.glob("*.bin")])
    if not has_weights:
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mtype = str(cfg.get("model_type", "unknown"))
    if mtype not in _SUPPORTED_CAUSAL_TYPES:
        return None
    ltypes = cfg.get("layer_types")
    attn_idxs = cfg.get("full_attn_idxs")
    if attn_idxs is None and isinstance(ltypes, list):
        attn_idxs = [i for i, t in enumerate(ltypes) if "attn" in str(t) or "attention" in str(t)]
    elif attn_idxs is None:
        attn_idxs = list(range(int(cfg.get("num_hidden_layers", 0))))
    return {
        "name": name,
        "path": str(sub),
        "model_type": mtype,
        "hidden_size": cfg.get("hidden_size"),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "full_attn_idxs": attn_idxs or [],
        "has_probes": (PROBES_DIR / f"{name}.pt").exists(),
        "has_sae": (SAES_DIR / f"{name}_mid_sae.pt").exists(),
    }


def list_local_models() -> list[dict[str, Any]]:
    """Return local CausalLM models in goldenbridge/models plus complete HF cache snapshots."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sub in sorted(MODELS_DIR.iterdir()):
        info = _scan_model_dir(sub, sub.name)
        if info and info["name"] not in seen:
            seen.add(info["name"])
            found.append(info)
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub.exists():
        for repo_dir in sorted(hf_hub.glob("models--*")):
            snaps = repo_dir / "snapshots"
            if not snaps.exists():
                continue
            name = repo_dir.name.split("--", 2)[-1]
            if name in seen:
                continue
            for snap in sorted(snaps.iterdir()):
                info = _scan_model_dir(snap, name)
                if info:
                    seen.add(name)
                    found.append(info)
                    break
    return found


def resolve_model_path(model_name_or_repo: str) -> str:
    """Resolve a local model name, HF cache snapshot, local path, or HuggingFace repo ID on the fly."""
    for m in list_local_models():
        if m["name"] == model_name_or_repo:
            return m["path"]
    local = MODELS_DIR / model_name_or_repo
    if (local / "config.json").exists():
        return str(local)
    p = Path(model_name_or_repo)
    if p.exists() and (p / "config.json").exists():
        return str(p)
    if "/" in model_name_or_repo and not model_name_or_repo.startswith(("/", ".")):
        return model_name_or_repo
    raise FileNotFoundError(f"Modelo no encontrado localmente ni como repo HF (org/modelo): {model_name_or_repo}")


class GoldenBridgeEngine:
    """CPU-friendly mechanistic interpretability & steering engine (LFM2 + Qwen2/Llama/Gemma)."""

    def __init__(
        self,
        model_path: str | Path,
        dtype: str = "float32",
        num_threads: int | None = None,
        device: str = "cpu",
        load_code_lora: bool = False,
    ) -> None:
        self.model_path = str(model_path)
        self.model_name = _clean_model_name(model_path)
        self.device = "cuda" if (device == "auto" and torch.cuda.is_available()) else device
        if num_threads is None:
            num_threads = max(1, min(8, (os.cpu_count() or 4) // 2))
        torch.set_num_threads(num_threads)

        self.dtype = torch.float32 if dtype == "float32" else (torch.float16 if dtype == "float16" else torch.bfloat16)
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=self.dtype,
            device_map=self.device,
            use_kernels=False,
        )
        self.lora_loaded = False
        self.adapter_file = ADAPTERS_DIR / f"{self.model_name}_code_lora.pt"
        if load_code_lora and self.adapter_file.exists():
            self._apply_lora_adapter(self.adapter_file)
        self.model.eval()
        self.load_seconds = time.perf_counter() - t0

        cfg = self.model.config
        self.num_layers: int = int(cfg.num_hidden_layers)
        self.hidden_size: int = int(cfg.hidden_size)
        raw_attn_idxs = getattr(cfg, "full_attn_idxs", None)
        raw_layer_types = getattr(cfg, "layer_types", None)
        if raw_attn_idxs:
            self.full_attn_idxs: set[int] = set(raw_attn_idxs)
        elif raw_layer_types:
            self.full_attn_idxs = {
                i for i, t in enumerate(raw_layer_types) if "attn" in str(t) or "attention" in str(t)
            }
        else:
            self.full_attn_idxs = set(range(self.num_layers))
        self.mlp_dim: int = int(_mlp_down_proj(self.model.model.layers[0]).in_features)
        self.layer_types: list[str] = [
            "attn" if i in self.full_attn_idxs else "conv"
            for i in range(self.num_layers)
        ]

        # Mid-semantic window: ~38% to 70% depth (for 16L -> layers 6..11)
        # Avoids early syntax layers (0..5) and late logit-spam layers (12..15)
        start_l = max(2, int(round(self.num_layers * 0.375)))
        end_l = min(self.num_layers - 3, int(round(self.num_layers * 0.69)))
        self.default_layers: list[int] = list(range(start_l, end_l + 1))

        self.probes: dict[str, dict[str, Any]] = {}
        self.probe_file = PROBES_DIR / f"{self.model_name}.pt"
        # Mid-semantic band (L7, L8, L9, L11 in 16L LFM2), leaving L12..L15 untouched for Spanish spelling.
        self.sae_layers: list[int] = sorted(
            {
                max(2, int(round(self.num_layers * 0.4375))),
                max(3, int(round(self.num_layers * 0.50))),
                max(4, int(round(self.num_layers * 0.5625))),
                min(self.num_layers - 4, int(round(self.num_layers * 0.6875))),
            }
        )
        self.sae_file = SAES_DIR / f"{self.model_name}_mid_sae.pt"
        self.sae_bundle: dict[str, Any] | None = None

    @torch.no_grad()
    def _apply_lora_adapter(self, path: Path) -> None:
        """Merge a saved pure-PyTorch LoRA adapter (W += (alpha/r) * B @ A) into weights."""
        data = torch.load(path, map_location="cpu", weights_only=False)
        mods = dict(self.model.named_modules())
        scale = float(data.get("alpha", 16.0)) / float(data.get("rank", 8))
        for name, (A, B) in data.get("deltas", {}).items():
            if name in mods and hasattr(mods[name], "weight"):
                w = mods[name].weight.data
                w.add_((scale * (B.float() @ A.float())).to(device=w.device, dtype=w.dtype))
        self.lora_loaded = True

    def architecture_summary(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dtype": str(self.dtype).replace("torch.", ""),
            "device": "cpu",
            "load_seconds": round(self.load_seconds, 2),
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "mlp_neurons_per_layer": self.mlp_dim,
            "total_mlp_neurons": self.num_layers * self.mlp_dim,
            "layer_types": self.layer_types,
            "full_attn_idxs": sorted(self.full_attn_idxs),
            "default_steering_layers": self.default_layers,
            "sae_layers": self.sae_layers,
            "sae_ready": self.sae_bundle is not None or self.sae_file.exists(),
        }

    # ------------------------------------------------------------------
    # 1. MECHANISTIC PROBING: PEAK-TOKEN NEURON DISCOVERY + FEATURE VECTORS
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _collect_activations(
        self, texts: list[str]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Collect per-layer:
        - residual stream mean [N, D]
        - SwiGLU MLP positive peak per passage [N, M] (max across tokens)
        - SwiGLU MLP mean per passage [N, M]
        """
        res_per_layer: list[list[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        mlp_max_per_layer: list[list[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        mlp_mean_per_layer: list[list[torch.Tensor]] = [[] for _ in range(self.num_layers)]

        cur_res: list[torch.Tensor | None] = [None] * self.num_layers
        cur_mlp_max: list[torch.Tensor | None] = [None] * self.num_layers
        cur_mlp_mean: list[torch.Tensor | None] = [None] * self.num_layers
        handles = []

        for idx, layer in enumerate(self.model.model.layers):
            def make_res_hook(li: int):
                def hook(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    s = t[0, 1:, :] if t.shape[1] > 3 else t[0]
                    cur_res[li] = s.float().mean(dim=0).cpu()
                return hook

            def make_mlp_hook(li: int):
                def pre_hook(_mod, inp):
                    a = inp[0]  # [1, seq_len, mlp_dim] = silu(w1(x)) * w3(x)
                    s = a[0, 1:, :].float() if a.shape[1] > 3 else a[0].float()
                    # Peak positive firing per neuron across tokens in the passage
                    cur_mlp_max[li] = s.max(dim=0).values.cpu()
                    cur_mlp_mean[li] = s.mean(dim=0).cpu()
                return pre_hook

            handles.append(layer.register_forward_hook(make_res_hook(idx)))
            handles.append(_mlp_down_proj(layer).register_forward_pre_hook(make_mlp_hook(idx)))

        try:
            for text in texts:
                enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=160)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                self.model(**enc, use_cache=False)
                for li in range(self.num_layers):
                    assert cur_res[li] is not None
                    res_per_layer[li].append(cur_res[li])
                    mlp_max_per_layer[li].append(cur_mlp_max[li])  # type: ignore[arg-type]
                    mlp_mean_per_layer[li].append(cur_mlp_mean[li])  # type: ignore[arg-type]
        finally:
            for h in handles:
                h.remove()

        return (
            [torch.stack(xs, dim=0) for xs in res_per_layer],
            [torch.stack(xs, dim=0) for xs in mlp_max_per_layer],
            [torch.stack(xs, dim=0) for xs in mlp_mean_per_layer],
        )

    def discover_concepts(
        self,
        concept_ids: list[str] | None = None,
        force: bool = False,
        progress_cb=None,
    ) -> dict[str, dict[str, Any]]:
        """Discover monosemantic SwiGLU neurons and residual steering directions for all concepts."""
        PROBES_DIR.mkdir(parents=True, exist_ok=True)
        if not force and self.probe_file.exists():
            saved = torch.load(self.probe_file, map_location="cpu", weights_only=False)
            if saved.get("model_name") == self.model_name and saved.get("version") == PROBE_VERSION:
                self.probes = saved["concepts"]
                needed = concept_ids or list(CONCEPTS.keys())
                if all(cid in self.probes for cid in needed):
                    return self.probes

        target_ids = concept_ids or list(CONCEPTS.keys())
        neg_cache: dict[tuple[str, ...], tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = {}

        for cid in target_ids:
            spec: ConceptSpec = CONCEPTS[cid]
            if progress_cb:
                progress_cb(
                    f"Sondeando neuronas para '{spec.name}' ({len(spec.positive)} pos / {len(spec.negative)} neg)..."
                )
            t0 = time.perf_counter()

            pos_res, pos_mlp_max, pos_mlp_mean = self._collect_activations(spec.positive)
            neg_key = tuple(spec.negative)
            if neg_key not in neg_cache:
                neg_cache[neg_key] = self._collect_activations(spec.negative)
            neg_res, neg_mlp_max, neg_mlp_mean = neg_cache[neg_key]

            directions = []
            neg_proj_means = []
            pos_proj_means = []
            pos_proj_p95s = []
            layer_snrs = []

            layer_top_neurons: list[list[dict[str, Any]]] = []
            all_neurons: list[NeuronInfo] = []

            eps = 1e-6
            for li in range(self.num_layers):
                # --- Residual stream concept direction ---
                p_r = pos_res[li]  # [Np, D]
                n_r = neg_res[li]  # [Nn, D]
                diff = p_r.mean(dim=0) - n_r.mean(dim=0)
                unit_dir = diff / (diff.norm() + eps)

                pos_proj = p_r @ unit_dir
                neg_proj = n_r @ unit_dir
                p_mean = float(pos_proj.mean().item())
                n_mean = float(neg_proj.mean().item())
                p_p95 = float(torch.quantile(pos_proj, 0.95).item())
                pooled_std = math.sqrt(
                    0.5 * (float(pos_proj.var().item()) + float(neg_proj.var().item())) + eps
                )
                snr = (p_mean - n_mean) / pooled_std

                directions.append(unit_dir)
                neg_proj_means.append(n_mean)
                pos_proj_means.append(p_mean)
                pos_proj_p95s.append(p_p95)
                layer_snrs.append(round(snr, 3))

                # --- Individual SwiGLU MLP Neuron Selectivity (Peak-Token Positive Firing) ---
                # Genuine monosemantic SwiGLU neurons spike positively on concept tokens
                p_pk = pos_mlp_max[li]  # [Np, M]
                n_pk = neg_mlp_max[li]  # [Nn, M]
                pm_pk = p_pk.mean(dim=0)
                nm_pk = n_pk.mean(dim=0)
                ps_pk = p_pk.std(dim=0)
                ns_pk = n_pk.std(dim=0)
                pooled = torch.sqrt(0.5 * (ps_pk * ps_pk + ns_pk * ns_pk) + 1e-4)
                delta = pm_pk - nm_pk
                cohens_d = delta / pooled

                # Require positive firing and genuinely higher peak than neutral passages
                valid_mask = (pm_pk > 0.12) & (delta > 0.05) & (pm_pk > nm_pk * 1.25)
                # Also reward neurons whose sentence-mean is also higher (sustained concept feature)
                mean_bonus = (pos_mlp_mean[li].mean(dim=0) > neg_mlp_mean[li].mean(dim=0)).float() * 0.25 + 0.75
                score = torch.where(valid_mask, cohens_d * mean_bonus, torch.zeros_like(cohens_d))

                top_vals, top_idxs = torch.topk(score, k=min(128, self.mlp_dim))
                p90_vec = torch.quantile(p_pk, 0.90, dim=0)

                l_neurons = []
                for rank_i in range(top_idxs.numel()):
                    if float(top_vals[rank_i].item()) <= 0.0:
                        break
                    ni = int(top_idxs[rank_i].item())
                    info = NeuronInfo(
                        layer=li,
                        neuron=ni,
                        layer_type=self.layer_types[li],
                        cohens_d=round(float(cohens_d[ni].item()), 3),
                        pos_peak_mean=round(float(pm_pk[ni].item()), 4),
                        neg_peak_mean=round(float(nm_pk[ni].item()), 4),
                        pos_peak_p90=round(float(p90_vec[ni].item()), 4),
                        polarity=1,
                    )
                    l_neurons.append(asdict(info))
                    if rank_i < 16:
                        all_neurons.append(info)
                layer_top_neurons.append(l_neurons)

            all_neurons.sort(key=lambda x: x.cohens_d, reverse=True)
            top_global = [asdict(n) for n in all_neurons[:40]]

            # Select optimal 4 mid-semantic layers (highest SNR inside mid-semantic band)
            mid_candidates = self.default_layers
            ranked_mid = sorted(mid_candidates, key=lambda l: layer_snrs[l], reverse=True)
            best_layers = sorted(ranked_mid[: min(4, len(ranked_mid))])

            self.probes[cid] = {
                "id": cid,
                "name": spec.name,
                "emoji": spec.emoji,
                "description": spec.description,
                "accent_color": spec.accent_color,
                "directions": torch.stack(directions, dim=0),  # [L, D]
                "neg_proj_means": neg_proj_means,
                "pos_proj_means": pos_proj_means,
                "pos_proj_p95s": pos_proj_p95s,
                "layer_snrs": layer_snrs,
                "best_layers": best_layers,
                "layer_top_neurons": layer_top_neurons,
                "top_global_neurons": top_global,
                "probe_seconds": round(time.perf_counter() - t0, 2),
            }

        torch.save(
            {
                "version": PROBE_VERSION,
                "model_name": self.model_name,
                "architecture": self.architecture_summary(),
                "concepts": self.probes,
            },
            self.probe_file,
        )
        return self.probes

    def get_concept_report(self, concept_id: str) -> dict[str, Any]:
        p = self.probes[concept_id]
        return {
            "id": p["id"],
            "name": p["name"],
            "emoji": p["emoji"],
            "description": p["description"],
            "accent_color": p["accent_color"],
            "layer_snrs": p["layer_snrs"],
            "layer_types": self.layer_types,
            "best_layers": p["best_layers"],
            "top_global_neurons": p["top_global_neurons"][:20],
            "probe_seconds": p["probe_seconds"],
        }

    # ------------------------------------------------------------------
    # 1B. ANTHROPIC-STYLE SHARED MID-BAND TopK SAE DISCOVERY
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _collect_multi_layer_tokens(self, texts: list[str], layers: list[int]) -> dict[int, list[torch.Tensor]]:
        """Collect per-token residual activations [T, D] across `layers` in a single pass per text."""
        per_layer: dict[int, list[torch.Tensor]] = {li: [] for li in layers}
        cur: dict[int, torch.Tensor] = {}
        handles = []
        for li in layers:
            def mk(layer_idx: int):
                def hk(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    cur[layer_idx] = (t[0, 1:, :] if t.shape[1] > 3 else t[0]).float().cpu()
                return hk
            handles.append(self.model.model.layers[li].register_forward_hook(mk(li)))
        try:
            for text in texts:
                cur.clear()
                enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=160)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                self.model(**enc, use_cache=False)
                for li in layers:
                    per_layer[li].append(cur[li])
        finally:
            for h in handles:
                h.remove()
        return per_layer

    def discover_sae(
        self,
        force: bool = False,
        expansion: int = 2,
        k: int = 16,
        epochs: int = 20,
        progress_cb=None,
    ) -> dict[str, Any]:
        """Train or load one reproducible shared TopK SAE across `self.sae_layers`."""
        if not force:
            if self.sae_bundle is not None:
                return self.sae_bundle
            loaded = load_sae_bundle(self.sae_file, self.model_name, self.sae_layers)
            if loaded is not None:
                self.sae_bundle = loaded
                return self.sae_bundle

        unique_texts, seen = [], set()
        for grp in [NEUTRAL_PASSAGES, SAE_GENERAL_CORPUS]:
            for t in grp:
                if t not in seen:
                    seen.add(t)
                    unique_texts.append(t)
        for spec in CONCEPTS.values():
            for t in [*spec.positive, *spec.hard_negatives]:
                if t not in seen:
                    seen.add(t)
                    unique_texts.append(t)

        if progress_cb:
            progress_cb(f"Recolectando activaciones {self.sae_layers} ({len(unique_texts)} pasajes) para TopK SAE...")
        per_layer_acts = self._collect_multi_layer_tokens(unique_texts, self.sae_layers)
        all_tokens = torch.cat([t for li in self.sae_layers for t in per_layer_acts[li]], dim=0)

        if progress_cb:
            progress_cb(f"Entrenando TopK SAE compartido {expansion}x (k={k}) sobre {all_tokens.shape[0]} tokens...")
        sae, metrics = train_shared_sae(all_tokens, expansion=expansion, k=k, epochs=epochs)

        W_U = self.model.get_output_embeddings().weight.detach().float().cpu()
        final_norm = getattr(self.model.model, "embedding_norm", None) or getattr(self.model.model, "norm", None)
        idx_map = {t: i for i, t in enumerate(unique_texts)}
        neu_idxs = [idx_map[t] for t in [*NEUTRAL_PASSAGES, *SAE_GENERAL_CORPUS]]

        concept_features: dict[str, list[dict[str, Any]]] = {}
        concept_layer_features: dict[str, dict[int, list[dict[str, Any]]]] = {}
        for cid, spec in CONCEPTS.items():
            pos_idxs = [idx_map[t] for t in spec.positive]
            hn_idxs = [idx_map[t] for t in spec.hard_negatives]
            per_l: dict[int, list[dict[str, Any]]] = {}
            for li in self.sae_layers:
                acts_li = per_layer_acts[li]
                per_l[li] = discover_sae_features(
                    sae=sae,
                    pos_acts=[acts_li[i] for i in pos_idxs],
                    hard_neg_acts=[acts_li[i] for i in hn_idxs],
                    neutral_acts=[acts_li[i] for i in neu_idxs],
                    W_U=W_U,
                    tokenizer=self.tokenizer,
                    keywords=spec.keywords,
                    final_norm=final_norm,
                    top_n=16,
                )
            concept_layer_features[cid] = per_l
            # Pooled summary across all mid-band layers for UI/CLI inspection.
            concept_features[cid] = discover_sae_features(
                sae=sae,
                pos_acts=[per_layer_acts[li][i] for li in self.sae_layers for i in pos_idxs],
                hard_neg_acts=[per_layer_acts[li][i] for li in self.sae_layers for i in hn_idxs],
                neutral_acts=[per_layer_acts[li][i] for li in self.sae_layers for i in neu_idxs],
                W_U=W_U,
                tokenizer=self.tokenizer,
                keywords=spec.keywords,
                final_norm=final_norm,
                top_n=16,
            )

        payload = {
            "version": SAE_VERSION,
            "model_name": self.model_name,
            "layers": self.sae_layers,
            "metrics": metrics,
            "concepts": concept_features,
            "layer_concepts": concept_layer_features,
            "state_dict": sae.state_dict(),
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
        return {
            "layers": self.sae_bundle["layers"],
            "metrics": self.sae_bundle["metrics"],
            "features": self.sae_bundle["concepts"].get(concept_id, []),
        }

    # ------------------------------------------------------------------
    # 2. GOLDEN BRIDGE HOOKS & STEERED GENERATION
    # ------------------------------------------------------------------
    def _build_steering_hooks(
        self,
        cfg: SteeringConfig,
        telemetry: dict[str, Any],
        is_code_prompt: bool = False,
    ) -> list[Any]:
        handles: list[Any] = []
        active_concepts: list[tuple[str, float]] = []

        if cfg.mode != "off" and cfg.concept and cfg.concept in self.probes and cfg.strength > 0:
            active_concepts.append((cfg.concept, float(cfg.strength)))
        if (
            cfg.mode != "off"
            and cfg.secondary_concept
            and cfg.secondary_concept in self.probes
            and cfg.secondary_strength > 0
            and cfg.secondary_concept != cfg.concept
        ):
            active_concepts.append((cfg.secondary_concept, float(cfg.secondary_strength)))

        watch_cid = cfg.concept if (cfg.concept and cfg.concept in self.probes) else None
        if watch_cid:
            telemetry["watched_concept"] = watch_cid
            telemetry["layer_proj_before"] = [[] for _ in range(self.num_layers)]
            telemetry["layer_proj_after"] = [[] for _ in range(self.num_layers)]
            telemetry["clamped_neurons"] = []
            telemetry["clamped_sae_features"] = []

        # Anthropic-style shared mid-band TopK SAE clamping (INV-03 exact error + L2 norm preservation).
        if cfg.mode == "sae_clamp" and active_concepts:
            bundle = self.discover_sae()
            sae = bundle["sae"]
            target_layers = cfg.layers if cfg.layers else list(bundle["layers"])
            top_k_f = max(1, min(16, int(cfg.sae_top_features)))

            recent_tokens: list[str] = []
            if cfg.subword_gating:
                def embed_pre_hook(_mod, inp):
                    ids = inp[0]
                    if ids.shape[1] == 1:
                        recent_tokens.append(self.tokenizer.decode([int(ids[0, -1].item())]))
                        if len(recent_tokens) > 256:
                            del recent_tokens[:-64]

                handles.append(self.model.model.embed_tokens.register_forward_pre_hook(embed_pre_hook))

            seen_tele: set[int] = set()
            for li in target_layers:
                if li < 0 or li >= self.num_layers:
                    continue
                feat_ids: list[int] = []
                targets: list[float] = []
                for cid, strength in active_concepts:
                    layer_feats = bundle.get("layer_concepts", {}).get(cid, {}).get(li) or bundle["concepts"].get(cid, [])
                    feats = layer_feats[:top_k_f]
                    if not feats:
                        continue
                    raw_w = [max(1e-4, float(f.get("omp_weight", f.get("cos_clean", 0.2)))) for f in feats]
                    f_ids = [int(f["feature_id"]) for f in feats]
                    combo_norm = float((torch.tensor(raw_w).unsqueeze(1) * sae.W_dec[f_ids].detach().float().cpu()).sum(0).norm().item())
                    # Gentle per-layer unit rotation (~0.23 at strength=1.9) across 4 mid-layers leaves L12..L15 intact.
                    scale = (float(strength) * 0.122) / max(combo_norm, 1e-6)
                    for f, w in zip(feats, raw_w):
                        fid = int(f["feature_id"])
                        if fid not in feat_ids:
                            feat_ids.append(fid)
                            targets.append(w * scale)
                        if cid == watch_cid and fid not in seen_tele:
                            seen_tele.add(fid)
                            telemetry["clamped_sae_features"].append(f)

                watch_vec = (
                    self.probes[watch_cid]["directions"][li].to(device=self.device, dtype=self.dtype)
                    if watch_cid and watch_cid in self.probes
                    else None
                )
                if not feat_ids:
                    continue

                def make_sae_hook(layer_idx: int, fids: list[int], tgts: list[float], wv: torch.Tensor | None):
                    def hook(_mod, _inp, out):
                        is_tuple = isinstance(out, tuple)
                        h = out[0] if is_tuple else out
                        if wv is not None:
                            telemetry["layer_proj_before"][layer_idx].append(float((h[0, -1] @ wv).float().item()))
                        is_prefill = h.shape[1] > 1
                        if is_prefill:
                            gate = 0.0 if (cfg.subword_gating and is_code_prompt) else 0.45
                        else:
                            gate = _compute_token_gate(recent_tokens, is_code_prompt=is_code_prompt) if cfg.subword_gating else 1.0
                        if gate > 0.0:
                            h_new = h.clone()
                            sl = h_new[:, -1:, :] if is_prefill else h_new
                            st, _ = sae_clamp_residual(sl, sae, fids, tgts, gate=gate, preserve_norm=cfg.preserve_norm)
                            if is_prefill:
                                h_new[:, -1:, :] = st
                            else:
                                h_new = st
                        else:
                            h_new = h
                        if wv is not None:
                            telemetry["layer_proj_after"][layer_idx].append(float((h_new[0, -1] @ wv).float().item()))
                        return (h_new,) + out[1:] if is_tuple else h_new

                    return hook

                handles.append(self.model.model.layers[li].register_forward_hook(make_sae_hook(li, feat_ids, targets, watch_vec)))
            return handles

        res_specs: dict[int, list[tuple[torch.Tensor, float, float, float]]] = {}
        mlp_specs: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}

        for cid, strength in active_concepts:
            probe = self.probes[cid]
            target_layers = cfg.layers if cfg.layers else probe["best_layers"]

            for li in target_layers:
                if li < 0 or li >= self.num_layers:
                    continue

                # Residual stream feature clamping (calibrated to 4 mid-semantic layers)
                if cfg.mode in ("feature_clamp", "hybrid"):
                    vec = probe["directions"][li].to(dtype=self.dtype)
                    n_mean = probe["neg_proj_means"][li]
                    p_mean = probe["pos_proj_means"][li]
                    eff_strength = strength * (0.90 if cfg.mode == "hybrid" else 1.0)
                    delta_span = max(0.05, p_mean - n_mean)
                    target_proj = n_mean + eff_strength * delta_span
                    res_specs.setdefault(li, []).append((vec, target_proj, n_mean, delta_span))

            # Individual SwiGLU MLP neuron clamping using the GLOBALLY strongest
            # monosemantic neurons in mid-semantic layers (e.g. L10#N2750, L11#N4487)
            # Excluding the final 4 logit-head layers prevents raw-token spam ("TNGTNG").
            if cfg.mode in ("neurons", "hybrid"):
                max_mlp_layer = max(4, self.num_layers - 4)
                allowed_layers = (
                    set(cfg.layers)
                    if cfg.layers
                    else set(range(max(3, self.num_layers // 4), max_mlp_layer))
                )
                candidates = []
                for li in sorted(allowed_layers):
                    for n in probe["layer_top_neurons"][li][:12]:
                        candidates.append(n)
                candidates.sort(key=lambda x: x["cohens_d"], reverse=True)
                total_k = max(1, min(32, cfg.top_k_neurons))
                selected = candidates[:total_k]

                by_layer: dict[int, list[dict[str, Any]]] = {}
                for n in selected:
                    by_layer.setdefault(n["layer"], []).append(n)

                n_scale = strength * (0.65 if cfg.mode == "neurons" else 0.38)
                for li, top_n in by_layer.items():
                    idxs = torch.tensor([n["neuron"] for n in top_n], dtype=torch.long)
                    targets = torch.tensor(
                        [min(2.2, n["pos_peak_p90"] * n_scale) for n in top_n],
                        dtype=self.dtype,
                    )
                    mlp_specs.setdefault(li, []).append((idxs, targets))

                if cid == watch_cid:
                    for n in selected[:24]:
                        telemetry["clamped_neurons"].append(
                            {
                                "layer": n["layer"],
                                "neuron": n["neuron"],
                                "layer_type": n["layer_type"],
                                "cohens_d": n["cohens_d"],
                                "pos_peak_mean": n["pos_peak_mean"],
                                "neg_peak_mean": n["neg_peak_mean"],
                            }
                        )

        for li, layer in enumerate(self.model.model.layers):
            watch_vec = (
                self.probes[watch_cid]["directions"][li].to(dtype=self.dtype)
                if watch_cid
                else None
            )
            layer_res = res_specs.get(li, [])

            if watch_vec is not None or layer_res:
                def make_res_hook(
                    layer_idx: int,
                    specs: list[tuple[torch.Tensor, float, float, float]],
                    w_vec: torch.Tensor | None,
                ):
                    def hook(_mod, _inp, out):
                        is_tuple = isinstance(out, tuple)
                        h = out[0] if is_tuple else out  # [B, T, D]
                        if w_vec is not None:
                            proj_before = float((h[0, -1] @ w_vec).float().item())
                            telemetry["layer_proj_before"][layer_idx].append(proj_before)

                        if specs:
                            # Protect user prompt tokens during prefill (T > 1): only steer the
                            # final generation-prompt token softly, and steer full strength on
                            # every generated token (T == 1) so user words are never mangled!
                            h_new = h.clone()
                            is_prefill = h_new.shape[1] > 1
                            target_slice = h_new[:, -1:, :] if is_prefill else h_new
                            orig_norm = target_slice.norm(dim=-1, keepdim=True)
                            for vec, target_proj, n_mean, delta_span in specs:
                                eff_tp = (n_mean + 0.55 * (target_proj - n_mean)) if is_prefill else target_proj
                                cur_proj = (target_slice @ vec).unsqueeze(-1)
                                boost = torch.clamp(eff_tp - cur_proj, min=0.0)
                                target_slice = target_slice + boost * vec
                            if cfg.preserve_norm:
                                new_norm = target_slice.norm(dim=-1, keepdim=True)
                                target_slice = target_slice * (orig_norm / (new_norm + 1e-6))
                            if is_prefill:
                                h_new[:, -1:, :] = target_slice
                            else:
                                h_new = target_slice
                            h = h_new

                        if w_vec is not None:
                            proj_after = float((h[0, -1] @ w_vec).float().item())
                            telemetry["layer_proj_after"][layer_idx].append(proj_after)

                        if is_tuple:
                            return (h,) + out[1:]
                        return h

                    return hook

                handles.append(layer.register_forward_hook(make_res_hook(li, layer_res, watch_vec)))

            layer_mlp = mlp_specs.get(li, [])
            if layer_mlp:
                def make_mlp_clamp_hook(
                    specs: list[tuple[torch.Tensor, torch.Tensor]],
                ):
                    def pre_hook(_mod, inp):
                        a = inp[0].clone()  # [B, T, M]
                        is_prefill = a.shape[1] > 1
                        for idxs, targets in specs:
                            if is_prefill:
                                a[:, -1:, idxs] = torch.maximum(a[:, -1:, idxs], targets * 0.6)
                            else:
                                a[:, :, idxs] = torch.maximum(a[:, :, idxs], targets)
                        return (a,) + inp[1:]

                    return pre_hook

                handles.append(_mlp_down_proj(layer).register_forward_pre_hook(make_mlp_clamp_hook(layer_mlp)))

        return handles

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        steering: SteeringConfig | None = None,
        max_new_tokens: int = 160,
        temperature: float = 0.5,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        system_prompt: str = "Eres un asistente útil y conversacional. Responde siempre en español claro y natural.",
    ) -> dict[str, Any]:
        """Generate a response with optional mechanistic steering hooks (100% neutral system prompt)."""
        cfg = steering or SteeringConfig(mode="off")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        telemetry: dict[str, Any] = {}
        handles = self._build_steering_hooks(cfg, telemetry, is_code_prompt=_is_code_prompt(prompt))

        t0 = time.perf_counter()
        try:
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "repetition_penalty": repetition_penalty,
                "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            }
            if temperature and temperature > 0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
            else:
                gen_kwargs["do_sample"] = False

            out = self.model.generate(**inputs, **gen_kwargs)
        finally:
            for h in handles:
                h.remove()

        dt = max(1e-4, time.perf_counter() - t0)
        gen_ids = out[0][prompt_len:]
        num_tokens = int(gen_ids.numel())
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        layer_profile = []
        if "layer_proj_before" in telemetry:
            for li in range(self.num_layers):
                b = telemetry["layer_proj_before"][li]
                a = telemetry["layer_proj_after"][li]
                layer_profile.append(
                    {
                        "layer": li,
                        "type": self.layer_types[li],
                        "before": round(sum(b) / len(b), 3) if b else 0.0,
                        "after": round(sum(a) / len(a), 3) if a else 0.0,
                    }
                )

        concept_hits: list[str] = []
        if cfg.concept and cfg.concept in CONCEPTS:
            lower = text.lower()
            concept_hits = [kw for kw in CONCEPTS[cfg.concept].keywords if kw in lower]

        return {
            "text": text,
            "prompt": prompt,
            "system_prompt_used": system_prompt,
            "model": self.model_name,
            "steering": asdict(cfg),
            "tokens_generated": num_tokens,
            "seconds": round(dt, 2),
            "tokens_per_sec": round(num_tokens / dt, 1),
            "concept_keyword_hits": concept_hits,
            "layer_profile": layer_profile,
            "clamped_neurons": telemetry.get("clamped_neurons", [])[:24],
            "clamped_sae_features": telemetry.get("clamped_sae_features", [])[:12],
        }
