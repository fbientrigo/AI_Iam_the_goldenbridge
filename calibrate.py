"""Discover concept neurons + calibrate Golden Bridge steering strengths on CPU."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import GoldenBridgeEngine, SteeringConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover neurons & test steering on a local LiquidAI model.")
    parser.add_argument(
        "--model",
        default=str(Path(__file__).resolve().parent / "models" / "LFM2-350M"),
        help="Path to local LiquidAI model folder",
    )
    parser.add_argument("--force", action="store_true", help="Recompute concept probes even if cached")
    parser.add_argument(
        "--prompt",
        default="¿Cómo hago un buen desayuno rápido?",
        help="Neutral everyday test prompt",
    )
    parser.add_argument("--max-tokens", type=int, default=85)
    args = parser.parse_args()

    eng = GoldenBridgeEngine(args.model, dtype="float32")
    arch = eng.architecture_summary()
    print(f"Loaded {arch['model_name']} ({arch['dtype']} CPU) in {arch['load_seconds']}s")
    print(
        f"Layers: {arch['num_layers']} (attn={arch['full_attn_idxs']}), "
        f"hidden={arch['hidden_size']}, MLP neurons/layer={arch['mlp_neurons_per_layer']} "
        f"(total={arch['total_mlp_neurons']:,})"
    )

    eng.discover_concepts(force=args.force, progress_cb=print)

    for cid in ["quantum", "quarks", "dna", "golden_gate"]:
        rep = eng.get_concept_report(cid)
        print(f"\n=== {rep['emoji']} {rep['name']} (probe {rep['probe_seconds']}s) ===")
        print("Layer SNRs:", rep["layer_snrs"])
        print("Best layers:", rep["best_layers"])
        top5 = [
            f"L{n['layer']}({n['layer_type']})#N{n['neuron']} d={n['cohens_d']:+.2f} (peak_pos={n['pos_peak_mean']:+.2f} vs peak_neg={n['neg_peak_mean']:+.2f})"
            for n in rep["top_global_neurons"][:5]
        ]
        print("Top 5 neurons:\n  " + "\n  ".join(top5))

    print(f"\nPrompt neutro: {args.prompt!r}")
    r0 = eng.generate(args.prompt, SteeringConfig(mode="off"), max_new_tokens=args.max_tokens, temperature=0.4)
    print(f"\n--- BASELINE (OFF) [{r0['tokens_per_sec']} tok/s] ---")
    print(r0["text"])

    tests = [
        ("quantum", "feature_clamp", 1.3),
        ("quantum", "feature_clamp", 1.8),
        ("quantum", "neurons", 1.4),
        ("quantum", "hybrid", 1.3),
        ("quarks", "feature_clamp", 1.6),
        ("quarks", "hybrid", 1.4),
        ("dna", "feature_clamp", 1.6),
        ("dna", "hybrid", 1.4),
        ("golden_gate", "hybrid", 1.4),
    ]
    for cid, mode, strength in tests:
        r = eng.generate(
            args.prompt,
            SteeringConfig(concept=cid, mode=mode, strength=strength, top_k_neurons=24),
            max_new_tokens=args.max_tokens,
            temperature=0.4,
        )
        hits = r["concept_keyword_hits"][:8]
        print(
            f"\n--- {cid.upper()} | mode={mode} | strength={strength} | hits({len(r['concept_keyword_hits'])})={hits} [{r['tokens_per_sec']} tok/s] ---"
        )
        print(r["text"])


if __name__ == "__main__":
    main()
