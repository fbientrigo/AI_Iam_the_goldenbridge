"""One-command showcase of Golden Bridge LiquidAI on CPU.

Demonstrates the EXACT SAME neutral prompt ('¿Cómo hago un buen desayuno rápido?')
with ZERO system-prompt hints across:
- Baseline (OFF)
- Física Cuántica (feature_clamp)
- Quarks y QCD (feature_clamp)
- ADN y Genética (feature_clamp & hybrid)
- Golden Gate Bridge (homenaje Anthropic)
- Mezcla simultánea Física Cuántica + ADN
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import GoldenBridgeEngine, SteeringConfig, list_local_models


def main() -> None:
    models = list_local_models()
    default_model = (
        next((m["path"] for m in models if "350M" in m["name"]), None)
        or (models[0]["path"] if models else str(Path(__file__).resolve().parent / "models" / "LFM2-350M"))
    )
    parser = argparse.ArgumentParser(description="Golden Bridge LiquidAI Showcase")
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--prompt", default="¿Cómo hago un buen desayuno rápido?")
    parser.add_argument("--max-tokens", type=int, default=85)
    args = parser.parse_args()

    eng = GoldenBridgeEngine(args.model, dtype="float32")
    eng.discover_concepts(progress_cb=print)

    print(f"Modelo: {eng.model_name} (CPU float32) | Prompt neutro: {args.prompt!r}\n")
    cases = [
        ("BASELINE (OFF)", SteeringConfig(mode="off")),
        ("⚛️ FÍSICA CUÁNTICA (feature_clamp α=1.9)", SteeringConfig(concept="quantum", mode="feature_clamp", strength=1.9)),
        ("🔴 QUARKS y QCD (feature_clamp α=2.1)", SteeringConfig(concept="quarks", mode="feature_clamp", strength=2.1)),
        ("🧬 ADN y GENÉTICA (feature_clamp α=1.8)", SteeringConfig(concept="dna", mode="feature_clamp", strength=1.8)),
        ("🧬 ADN y GENÉTICA (hybrid α=1.7 + 10 neuronas)", SteeringConfig(concept="dna", mode="hybrid", strength=1.7, top_k_neurons=10)),
        ("🌉 GOLDEN GATE (feature_clamp α=2.0)", SteeringConfig(concept="golden_gate", mode="feature_clamp", strength=2.0)),
        (
            "⚛️+🧬 MEZCLA CUÁNTICA + ADN (feature_clamp)",
            SteeringConfig(
                concept="quantum",
                mode="feature_clamp",
                strength=1.4,
                secondary_concept="dna",
                secondary_strength=1.4,
            ),
        ),
    ]

    for label, cfg in cases:
        res = eng.generate(args.prompt, cfg, max_new_tokens=args.max_tokens, temperature=0.4)
        hits = res["concept_keyword_hits"][:8]
        print("=" * 78)
        print(f"{label}  |  {res['tokens_per_sec']} tok/s  |  hits={hits}")
        print("-" * 78)
        print(res["text"])
        print()


if __name__ == "__main__":
    main()
