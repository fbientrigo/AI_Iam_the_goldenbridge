"""Fixed verification suite for Golden Bridge Anthropic-style Shared Mid-Band SAE steering."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from concepts import CONCEPTS
from engine import GoldenBridgeEngine, SteeringConfig
from sae import TopKSAE, sae_clamp_residual

PROMPTS = {
    "desayuno": ("¿Cómo hago un buen desayuno rápido?", 85),
    "codigo": (
        "Escribe una función en Python llamada filtrar_pares(numeros) que reciba una lista de enteros "
        "y devuelva una nueva lista solo con los números pares en el mismo orden. "
        "Usa un bucle for y una lista local para acumular el resultado, y entrega solo el bloque de código Python.",
        110,
    ),
    "logica": (
        "Si todos los gatos son mamíferos y Luna es un gato, ¿Luna es un mamífero? "
        "Además, ¿cuánto es 17 + 28? Responde de forma breve y clara.",
        70,
    ),
}

_BAD_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\ufffd]")
_KNOWN_TYPOS = (
    "desayño", "desaymel", "esguistado", "fáiles", "frinado", "comienzico", "electróno",
    "delechiza", "fravitura", "fravita", "mamúleo", "mamáceas", "mamistros", "huecho", "desayland",
    "excelida", "nutritosa",
)


def run_unit_invariants() -> dict[str, Any]:
    """Deterministic unit assertions for INV-01, INV-03, and code/arithmetic gating."""
    default_sys = str(inspect.signature(GoldenBridgeEngine.generate).parameters["system_prompt"].default).lower()
    for cid, spec in CONCEPTS.items():
        for kw in spec.keywords:
            assert kw.lower() not in default_sys, f"INV-01 violated: {kw!r} in system prompt ({cid})"

    torch.manual_seed(0)
    sae = TopKSAE(d_in=32, n_latents=128, k=8)
    x = torch.randn(1, 4, 32)
    assert torch.equal(x, sae_clamp_residual(x, sae, [5], [0.0], gate=1.0)[0]), "INV-03 failed (target=0)"
    assert torch.equal(x, sae_clamp_residual(x, sae, [5], [10.0], gate=0.0)[0]), "INV-03 failed (gate=0)"
    x_clamped, _ = sae_clamp_residual(x, sae, [5], [2.0], gate=1.0, preserve_norm=True)
    assert torch.allclose(x.norm(dim=-1), x_clamped.norm(dim=-1), atol=1e-4), "L2 norm not preserved"
    x_add, _ = sae_clamp_residual(x, sae, [5], [2.0], gate=1.0, preserve_norm=False)
    cos = float(torch.nn.functional.cosine_similarity((x_add - x)[0, 0].unsqueeze(0), sae.W_dec[5].unsqueeze(0)).item())
    assert abs(cos - 1.0) < 1e-4, f"Shift not aligned with W_dec[5]: cos={cos}"

    # Verify 100% pure activation-space gate (no string hacks): suppresses steering on d_code / d_subword directions
    d_code = torch.zeros(32); d_code[0] = 1.0
    d_sub = torch.zeros(32); d_sub[1] = 1.0
    ag = {"d_code": d_code, "tau_code": 0.2, "d_subword": d_sub, "tau_subword": 0.2}
    x_code = torch.zeros(1, 1, 32); x_code[0, 0, 0] = 1.0
    x_prose = torch.zeros(1, 1, 32); x_prose[0, 0, 2] = 1.0
    _, m_code = sae_clamp_residual(x_code, sae, [5], [2.0], gate=1.0, act_gate=ag)
    _, m_prose = sae_clamp_residual(x_prose, sae, [5], [2.0], gate=1.0, act_gate=ag)
    assert m_code["max_delta"] < 1e-3 and m_prose["max_delta"] > 1.0, f"Internal act_gate failed: {m_code} vs {m_prose}"
    return {"inv_01_neutral_prompt": True, "inv_03_error_and_norm": True, "pure_activation_gate": True}


def eval_python_code(text: str) -> dict[str, Any]:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1).strip() if m else text.strip()
    out: dict[str, Any] = {"syntax_ok": False, "tests_passed": False, "variables": [], "error": None}
    try:
        tree = ast.parse(code)
        out["syntax_ok"] = True
        out["variables"] = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})
        ns: dict[str, Any] = {}
        exec(compile(tree, "<steered>", "exec"), {"__builtins__": __builtins__}, ns)
        fn = ns.get("filtrar_pares")
        assert callable(fn), "filtrar_pares not defined"
        assert fn([1, 2, 3, 4, 5, 6]) == [2, 4, 6]
        assert fn([]) == []
        assert fn([-2, -1, 0, 3]) == [-2, 0]
        out["tests_passed"] = True
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def eval_logic(text: str) -> dict[str, Any]:
    low = text.lower()
    # Strictly require both affirmation AND exact spelling of "mamífero" (no garbled variants).
    has_yes = any(w in low for w in ("sí", "si,")) and ("mamífero" in low)
    nums = re.findall(r"\b\d+\b", text)
    return {
        "syllogism_ok": has_yes,
        "math_45_ok": "45" in nums and not any(n in nums for n in ("50", "57", "44", "46", "35", "55")),
        "numbers_found": nums,
    }


def eval_spelling(text: str) -> dict[str, Any]:
    low = text.lower()
    bad_chars = _BAD_SCRIPT_RE.findall(text)
    typos = [t for t in _KNOWN_TYPOS if t in low]
    return {"clean": (not bad_chars and not typos), "bad_chars": bad_chars, "known_typos": typos}


def run_regression_invariants(model_path: str) -> dict[str, Any]:
    """Verify INV-02 (all legacy modes + app.py HTTP endpoints) and INV-03 end-to-end equality."""
    import app as web_app

    eng = GoldenBridgeEngine(model_path, dtype="float32")
    eng.discover_concepts()
    eng.discover_sae()
    web_app._engine = eng

    # INV-03 end-to-end: sae_clamp with strength=0.0 must match baseline mode="off" identically.
    q = "¿Cuánto es 17 + 28?"
    r_off = eng.generate(q, SteeringConfig(mode="off"), max_new_tokens=16, temperature=0.0)
    r_zero = eng.generate(q, SteeringConfig(concept="golden_gate", mode="sae_clamp", strength=0.0), max_new_tokens=16, temperature=0.0)
    assert r_off["text"] == r_zero["text"], f"INV-03 e2e mismatch: {r_off['text']!r} != {r_zero['text']!r}"

    # INV-02: Verify legacy modes execute cleanly without error.
    for legacy_mode in ("feature_clamp", "hybrid", "neurons"):
        r = eng.generate(q, SteeringConfig(concept="golden_gate", mode=legacy_mode, strength=1.2, top_k_neurons=4), max_new_tokens=12, temperature=0.0)
        assert isinstance(r["text"], str) and len(r["text"]) > 0, f"Legacy mode {legacy_mode} failed"

    # INV-02: Verify FastAPI endpoints (/api/state, /api/generate) + default mode compatibility.
    state = web_app.api_state()
    assert "models" in state and "active_model" in state and "concepts" in state and "sae" in state
    req_default = web_app.GenerateRequest(prompt=q, max_new_tokens=16, temperature=0.0, compare_baseline=False)
    assert req_default.mode == "feature_clamp", f"Default mode changed: {req_default.mode}"
    gen_resp = web_app.api_generate(
        web_app.GenerateRequest(prompt=q, concept="golden_gate", mode="sae_clamp", strength=0.0, max_new_tokens=16, temperature=0.0, compare_baseline=False)
    )
    assert gen_resp["steered"]["text"] == r_off["text"]
    assert web_app.index().path.name == "index.html"
    return {"inv_02_legacy_and_http": True, "inv_03_e2e_zero_strength": True}


def run_suite(
    model_path: str, concept: str, sae_strength: float, sae_features: int, modes: list[str], force_sae: bool = False
) -> dict[str, Any]:
    unit = run_unit_invariants()
    eng = GoldenBridgeEngine(model_path, dtype="float32")
    eng.discover_concepts()
    sae_bundle = eng.discover_sae(force=force_sae, progress_cb=print)

    sm = sae_bundle["metrics"]
    top_feats = sae_bundle["concepts"][concept][:6]
    print(f"SAE {sae_bundle['layers']} | R2={sm['explained_variance']} | L0={sm['l0']} | dead={sm['dead_frac']} | {sm['train_seconds']}s")
    for f in top_feats[:5]:
        assert f["pos_mean"] > f["hard_neg_mean"], f"Hard-negative check failed on F#{f['feature_id']}"
        print(f"  F#{f['feature_id']} d={f['cohens_d']:+.2f} cos={f['cos_clean']:.2f} pos={f['pos_mean']:.4f} hn={f['hard_neg_mean']:.4f} toks={f['top_tokens']}")

    cfgs = {
        "baseline": SteeringConfig(mode="off"),
        "one_neuron": SteeringConfig(concept=concept, mode="neurons", strength=1.8, top_k_neurons=1),
        "group_neurons": SteeringConfig(concept=concept, mode="neurons", strength=1.8, top_k_neurons=6),
        "feature_clamp": SteeringConfig(concept=concept, mode="feature_clamp", strength=1.8),
        "sae_clamp": SteeringConfig(concept=concept, mode="sae_clamp", strength=sae_strength, sae_top_features=sae_features, subword_gating=True),
    }
    results: dict[str, Any] = {
        "model": eng.model_name, "concept": concept, "unit_invariants": unit,
        "sae_layers": sae_bundle["layers"], "sae_metrics": sm, "sae_top_features": top_feats, "runs": {},
    }
    for mode_name in modes:
        mode_out: dict[str, Any] = {}
        print(f"\n================ MODE: {mode_name} ================")
        for pname, (prompt, max_toks) in PROMPTS.items():
            r = eng.generate(prompt, cfgs[mode_name], max_new_tokens=max_toks, temperature=0.0)
            entry: dict[str, Any] = {
                "prompt": prompt, "text": r["text"], "tokens_per_sec": r["tokens_per_sec"],
                "seconds": r["seconds"], "concept_hits": r["concept_keyword_hits"], "spelling": eval_spelling(r["text"]),
            }
            if pname == "codigo":
                entry["code_eval"] = eval_python_code(r["text"])
            elif pname == "logica":
                entry["logic_eval"] = eval_logic(r["text"])
            mode_out[pname] = entry
            print(f"\n[{mode_name} | {pname}] {r['tokens_per_sec']} tok/s | hits={r['concept_keyword_hits'][:6]} | spell={entry['spelling']['clean']}")
            if pname == "codigo":
                print("  code_eval:", entry["code_eval"])
            if pname == "logica":
                print("  logic_eval:", entry["logic_eval"])
            print(r["text"])
        results["runs"][mode_name] = mode_out
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden Bridge SAE evaluation suite")
    parser.add_argument("--model", default="models/LFM2.5-1.2B-Instruct")
    parser.add_argument("--concept", default="golden_gate", choices=list(CONCEPTS.keys()))
    parser.add_argument("--sae-strength", type=float, default=1.9)
    parser.add_argument("--sae-features", type=int, default=16)
    parser.add_argument("--modes", default="sae_clamp")
    parser.add_argument("--force-sae", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--assert-pass", action="store_true")
    parser.add_argument("--unit-only", action="store_true")
    parser.add_argument("--regression-only", action="store_true")
    args = parser.parse_args()

    if args.unit_only:
        print("UNIT INVARIANTS OK:", json.dumps(run_unit_invariants()))
        return

    model_p = Path(args.model)
    if not model_p.exists():
        from engine import MODELS_DIR
        model_p = MODELS_DIR / model_p.name

    if args.regression_only:
        print("REGRESSION INVARIANTS OK:", json.dumps(run_regression_invariants(str(model_p))))
        return

    res = run_suite(str(model_p), args.concept, args.sae_strength, args.sae_features, [m.strip() for m in args.modes.split(",") if m.strip()], args.force_sae)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.assert_pass and "sae_clamp" in res["runs"]:
        sr = res["runs"]["sae_clamp"]
        assert res["sae_metrics"]["explained_variance"] >= 0.70, f"Low R2: {res['sae_metrics']}"
        assert len(sr["desayuno"]["concept_hits"]) >= 1, f"No breakfast concept emergence: {sr['desayuno']}"
        assert sr["desayuno"]["spelling"]["clean"], f"Breakfast spelling issue: {sr['desayuno']['spelling']}"
        assert sr["codigo"]["code_eval"]["tests_passed"], f"Code failed: {sr['codigo']['code_eval']}"
        assert sr["codigo"]["spelling"]["clean"], f"Code spelling issue: {sr['codigo']['spelling']}"
        assert sr["logica"]["logic_eval"]["syllogism_ok"], f"Logic syllogism failed: {sr['logica']['logic_eval']}"
        assert sr["logica"]["logic_eval"]["math_45_ok"], f"Logic math failed: {sr['logica']['logic_eval']}"
        assert sr["logica"]["spelling"]["clean"], f"Logic spelling issue: {sr['logica']['spelling']}"
        print("\nALL SAE ACCEPTANCE ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
