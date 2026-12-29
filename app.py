"""FastAPI server for the Golden Bridge LiquidAI Interactive Neuron Steering Lab."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

from concepts import CONCEPTS
from engine import GoldenBridgeEngine, SteeringConfig, list_local_models, resolve_model_path

app = FastAPI(title="Golden Bridge LiquidAI Lab")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_lock = threading.Lock()
_engine: GoldenBridgeEngine | None = None


def get_engine() -> GoldenBridgeEngine:
    global _engine
    if _engine is None:
        models = list_local_models()
        if not models:
            raise RuntimeError("No hay modelos LiquidAI descargados en goldenbridge/models/")
        preferred = os.environ.get("GOLDENBRIDGE_MODEL")
        target = None
        if preferred:
            target = next((m["path"] for m in models if m["name"] == preferred), None)
        if target is None:
            target = next((m["path"] for m in models if "1.2B" in m["name"]), models[0]["path"])
        _engine = GoldenBridgeEngine(target, dtype="float32", load_code_lora=True)
        _engine.discover_concepts()
        if _engine.sae_file.exists():
            _engine.discover_sae()
    return _engine


class LoadModelRequest(BaseModel):
    model_name: str
    train_sae: bool = False
    load_code_lora: bool = True


class GenerateRequest(BaseModel):
    prompt: str
    concept: str | None = "quantum"
    mode: str = "feature_clamp"  # "sae_clamp", "feature_clamp", "hybrid", "neurons", "off"
    strength: float = Field(default=1.9, ge=0.0, le=6.0)
    top_k_neurons: int = Field(default=12, ge=1, le=64)
    sae_top_features: int = Field(default=16, ge=1, le=16)
    subword_gating: bool = True
    layers: list[int] | None = None
    preserve_norm: bool = True
    secondary_concept: str | None = None
    secondary_strength: float = Field(default=0.0, ge=0.0, le=10.0)
    max_new_tokens: int = Field(default=140, ge=16, le=400)
    temperature: float = Field(default=0.45, ge=0.0, le=1.5)
    compare_baseline: bool = True


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
def api_state() -> dict[str, Any]:
    with _lock:
        eng = get_engine()
        return {
            "models": list_local_models(),
            "active_model": eng.architecture_summary(),
            "concepts": {cid: eng.get_concept_report(cid) for cid in CONCEPTS.keys()},
            "sae": {cid: eng.get_sae_report(cid) for cid in CONCEPTS.keys()},
        }


@app.post("/api/load_model")
def api_load_model(req: LoadModelRequest) -> dict[str, Any]:
    global _engine
    try:
        target = resolve_model_path(req.model_name.strip())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    with _lock:
        _engine = GoldenBridgeEngine(target, dtype="float32", load_code_lora=req.load_code_lora)
        _engine.discover_concepts()
        if req.train_sae or _engine.sae_file.exists():
            _engine.discover_sae()
        return {
            "models": list_local_models(),
            "active_model": _engine.architecture_summary(),
            "concepts": {cid: _engine.get_concept_report(cid) for cid in CONCEPTS.keys()},
            "sae": {cid: _engine.get_sae_report(cid) for cid in CONCEPTS.keys()},
        }


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> dict[str, Any]:
    with _lock:
        eng = get_engine()
        steering = SteeringConfig(
            concept=None if (not req.concept or req.concept == "off") else req.concept,
            mode="off" if (not req.concept or req.concept == "off") else req.mode,
            strength=req.strength,
            top_k_neurons=req.top_k_neurons,
            sae_top_features=req.sae_top_features,
            subword_gating=req.subword_gating,
            layers=req.layers,
            preserve_norm=req.preserve_norm,
            secondary_concept=req.secondary_concept if req.secondary_concept not in (None, "", "off") else None,
            secondary_strength=req.secondary_strength,
        )

        baseline = None
        if req.compare_baseline and steering.mode != "off":
            baseline = eng.generate(
                req.prompt,
                SteeringConfig(mode="off"),
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
            )

        steered = eng.generate(
            req.prompt,
            steering,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
        return {"baseline": baseline, "steered": steered}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8765"))
    print(f"Starting Golden Bridge LiquidAI Lab on http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
