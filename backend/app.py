"""FastAPI backend serving fault-detection benchmarks, telemetry, and static UI."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from detector.evaluate import evaluate_predictions, run_benchmark
from detector.features import extract_features
from detector.models import (
    IsolationForestDetector,
    RuleBasedDetector,
    ZScoreDetector,
)
from detector.simulator import simulate

app = FastAPI(title="Detector Fault Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=32)
def _cached_benchmark(
    train_seed: int,
    val_seed: int,
    num_test_seeds: int,
    target_far: float,
    n: int,
) -> Dict[str, Any]:
    test_seeds = tuple(range(val_seed + 1, val_seed + 1 + num_test_seeds))
    return run_benchmark(
        train_seed=train_seed,
        val_seed=val_seed,
        test_seeds=test_seeds,
        target_far=target_far,
        n=n,
    )


@lru_cache(maxsize=32)
def _cached_signal(
    train_seed: int,
    val_seed: int,
    test_seed: int,
    target_far: float,
    n: int,
) -> Dict[str, Any]:
    sim_tr = simulate(train_seed, n=n)
    sim_va = simulate(val_seed, n=n)
    sim_te = simulate(test_seed, n=n)

    f_tr = extract_features(sim_tr.x)
    f_va = extract_features(sim_va.x)
    f_te = extract_features(sim_te.x)

    detectors = [
        ZScoreDetector(),
        IsolationForestDetector(n_estimators=200, random_state=0),
        RuleBasedDetector(frozen_run_length=2),
    ]

    det_payload: Dict[str, Any] = {}
    for det in detectors:
        det.fit(sim_tr.x, f_tr, sim_tr.y)
        thr = det.calibrate(sim_va.x, f_va, sim_va.y, target_far=target_far)
        scores = det.score(sim_te.x, f_te)
        pred = scores > thr
        metrics = evaluate_predictions(pred, sim_te.y, sim_te.kind, sim_te.events)
        # Cap sentinel scores (e.g., 1e6 for frozen) for clean chart scaling
        vis_scores = [round(float(min(s, thr * 4.0 + 1.0)), 4) for s in scores]
        det_payload[det.name] = {
            "threshold": round(float(thr), 4),
            "predictions": [int(v) for v in pred],
            "scores": vis_scores,
            "metrics": metrics,
        }

    return {
        "seed": test_seed,
        "n": n,
        "x": [round(float(v), 4) for v in sim_te.x],
        "y": [int(v) for v in sim_te.y],
        "kind": [str(k) for k in sim_te.kind],
        "events": [
            {"kind": ev.kind, "start": ev.start, "end": ev.end}
            for ev in sim_te.events
        ],
        "detectors": det_payload,
    }


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/benchmark")
def get_benchmark(
    train_seed: int = Query(1, ge=0, le=1000),
    val_seed: int = Query(2, ge=0, le=1000),
    num_test_seeds: int = Query(10, ge=1, le=30),
    target_far: float = Query(0.01, gt=0.0001, lt=0.25),
    n: int = Query(6000, ge=1000, le=12000),
) -> Dict[str, Any]:
    return _cached_benchmark(train_seed, val_seed, num_test_seeds, target_far, n)


@app.get("/api/signal")
def get_signal(
    train_seed: int = Query(1, ge=0, le=1000),
    val_seed: int = Query(2, ge=0, le=1000),
    test_seed: int = Query(3, ge=0, le=1000),
    target_far: float = Query(0.01, gt=0.0001, lt=0.25),
    n: int = Query(6000, ge=1000, le=12000),
) -> Dict[str, Any]:
    return _cached_signal(train_seed, val_seed, test_seed, target_far, n)


FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
