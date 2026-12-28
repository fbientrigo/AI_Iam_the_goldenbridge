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

from concepts import CONCEPTS, ConceptSpec

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
PROBES_DIR = PROJECT_ROOT / "probes"
PROBE_VERSION = 3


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
    mode: str = "feature_clamp"  # "feature_clamp", "hybrid", "neurons", "off"
    strength: float = 1.9  # Calibrated multiplier over natural concept activation
    top_k_neurons: int = 12  # Number of global champion MLP neurons to clamp (in neurons/hybrid)
    layers: list[int] | None = None  # None = auto-selected optimal mid-semantic layers
    preserve_norm: bool = True
    # Optional secondary concept for blending (e.g., quantum + dna)
    secondary_concept: str | None = None
    secondary_strength: float = 0.0


def list_local_models() -> list[dict[str, Any]]:
    """Return all downloaded LiquidAI models in goldenbridge/models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    found = []
    for sub in sorted(MODELS_DIR.iterdir()):
        cfg_path = sub / "config.json"
        has_weights = any(sub.glob("*.safetensors")) or any(sub.glob("*.bin"))
        if sub.is_dir() and cfg_path.exists() and has_weights:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            ltypes = cfg.get("layer_types")
            attn_idxs = cfg.get("full_attn_idxs")
            if attn_idxs is None and isinstance(ltypes, list):
                attn_idxs = [i for i, t in enumerate(ltypes) if "attn" in str(t) or "attention" in str(t)]
            found.append(
                {
                    "name": sub.name,
                    "path": str(sub),
                    "model_type": cfg.get("model_type", "unknown"),
                    "hidden_size": cfg.get("hidden_size"),
                    "num_hidden_layers": cfg.get("num_hidden_layers"),
                    "full_attn_idxs": attn_idxs or [],
                    "has_probes": (PROBES_DIR / f"{sub.name}.pt").exists(),
                }
            )
    return found


class GoldenBridgeEngine:
    """CPU-friendly mechanistic interpretability & steering engine for LFM2."""

    def __init__(
        self,
        model_path: str | Path,
        dtype: str = "float32",
        num_threads: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_name = self.model_path.name
        if num_threads is None:
            num_threads = max(1, min(8, (os.cpu_count() or 4) // 2))
        torch.set_num_threads(num_threads)

        self.dtype = torch.float32 if dtype == "float32" else torch.bfloat16
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            dtype=self.dtype,
            device_map="cpu",
        )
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
            self.full_attn_idxs = set()
        self.mlp_dim: int = int(self.model.model.layers[0].feed_forward.w2.in_features)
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
            handles.append(layer.feed_forward.w2.register_forward_pre_hook(make_mlp_hook(idx)))

        try:
            for text in texts:
                enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=160)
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
    # 2. GOLDEN BRIDGE HOOKS & STEERED GENERATION
    # ------------------------------------------------------------------
    def _build_steering_hooks(
        self,
        cfg: SteeringConfig,
        telemetry: dict[str, Any],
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
                total_k = max(4, min(32, cfg.top_k_neurons))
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

                handles.append(layer.feed_forward.w2.register_forward_pre_hook(make_mlp_clamp_hook(layer_mlp)))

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
        prompt_len = int(inputs["input_ids"].shape[1])

        telemetry: dict[str, Any] = {}
        handles = self._build_steering_hooks(cfg, telemetry)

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
        }
