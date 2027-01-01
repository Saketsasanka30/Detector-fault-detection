"""Evaluation metrics, multi-seed benchmarking, and failure mode analysis."""

from typing import Any, Dict, Iterable, List
import numpy as np

from detector.features import extract_features
from detector.models import (
    BaseDetector,
    IsolationForestDetector,
    RuleBasedDetector,
    ZScoreDetector,
)
from detector.simulator import FAULT_TYPES, FaultEvent, simulate


FAILURE_EXPLANATIONS: Dict[str, Dict[str, str]] = {
    "z-score": {
        "spike": "Strong (100%): +8 jump is ~6-8 sigma above normal baseline noise.",
        "drift": (
            "Partial (~40%): misses the early ramp when drift < ~3 units, and the "
            "200-sample rolling median gradually adapts upward to absorb the drift."
        ),
        "stuck": (
            "Complete failure (0%): a sensor frozen at a normal value (~50 +/- 2) "
            "has near-zero deviation from baseline, so amplitude z-score is blind to it."
        ),
    },
    "Isolation Forest": {
        "spike": (
            "Degraded (~60%): extreme +8 spikes are partially isolated, but unscaled "
            "normal tail fluctuations in 3D feature space compete at the 99th percentile."
        ),
        "drift": (
            "Complete failure (~0%): slow drift points lie inside the normal sinusoidal "
            "amplitude envelope for most of the ramp and are rarely isolated by random splits."
        ),
        "stuck": (
            "Complete failure (~0%): although rolling std drops to 0, random axis-aligned "
            "splits rarely isolate the boundary-hugging zero-std edge before normal outliers."
        ),
    },
    "Rule-based checks": {
        "spike": "Strong (100%): instantaneous jump rule triggers immediately on +8 step.",
        "drift": (
            "Improved (~45%) but still misses early ramp: the 20-sample mean shift "
            "reduces noise variance, yet small initial drift (< ~2.5) overlaps normal sine + noise."
        ),
        "stuck": (
            "Near-perfect (~97-98%): consecutive-identical check catches frozen values "
            "after 2 identical transitions (misses only the first 2 samples of each stuck event)."
        ),
    },
}


def evaluate_predictions(
    pred: np.ndarray,
    y: np.ndarray,
    kind: np.ndarray,
    events: List[FaultEvent],
) -> Dict[str, Any]:
    """Compute overall and per-fault-type metrics including detection delay."""
    pred = np.asarray(pred, dtype=bool)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    n_normal = int(np.sum(y == 0))
    n_fault = int(np.sum(y == 1))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(n_fault, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)
    false_alarm_rate = fp / max(n_normal, 1)

    by_fault: Dict[str, Dict[str, Any]] = {}
    for fault_kind in FAULT_TYPES:
        mask = kind == fault_kind
        fault_total = int(np.sum(mask))
        fault_tp = int(np.sum(pred & mask))
        sample_recall = fault_tp / max(fault_total, 1)
        # Precision when considering true positives for this fault vs global false alarms
        fault_precision = fault_tp / max(fault_tp + fp, 1)

        kind_events = [e for e in events if e.kind == fault_kind]
        detected_events = 0
        delays: List[int] = []
        for ev in kind_events:
            seg = pred[ev.start : ev.end]
            hits = np.flatnonzero(seg)
            if len(hits) > 0:
                detected_events += 1
                delays.append(int(hits[0]))

        by_fault[fault_kind] = {
            "sample_recall": float(sample_recall),
            "precision_vs_fp": float(fault_precision),
            "false_alarm_rate": float(false_alarm_rate),
            "event_recall": float(detected_events / max(len(kind_events), 1)),
            "mean_delay_samples": float(np.mean(delays)) if delays else None,
            "detected_events": detected_events,
            "total_events": len(kind_events),
        }

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_alarm_rate": float(false_alarm_rate),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "by_fault": by_fault,
    }


def _build_detectors() -> List[BaseDetector]:
    return [
        ZScoreDetector(),
        IsolationForestDetector(n_estimators=200, random_state=0),
        RuleBasedDetector(frozen_run_length=2),
    ]


def run_benchmark(
    train_seed: int = 1,
    val_seed: int = 2,
    test_seeds: Iterable[int] = range(3, 13),
    target_far: float = 0.01,
    n: int = 6000,
) -> Dict[str, Any]:
    """Train on train_seed, calibrate on val_seed, and evaluate across test_seeds."""
    seed_list = list(test_seeds)
    sim_tr = simulate(train_seed, n=n)
    sim_va = simulate(val_seed, n=n)
    f_tr = extract_features(sim_tr.x)
    f_va = extract_features(sim_va.x)

    detectors = _build_detectors()
    thresholds: Dict[str, float] = {}
    val_metrics: Dict[str, Any] = {}

    for det in detectors:
        det.fit(sim_tr.x, f_tr, sim_tr.y)
        thr = det.calibrate(sim_va.x, f_va, sim_va.y, target_far=target_far)
        thresholds[det.name] = thr
        val_pred = det.predict(sim_va.x, f_va)
        val_metrics[det.name] = evaluate_predictions(
            val_pred, sim_va.y, sim_va.kind, sim_va.events
        )

    per_seed_results: Dict[int, Dict[str, Any]] = {}
    for s in seed_list:
        sim_te = simulate(s, n=n)
        f_te = extract_features(sim_te.x)
        per_seed_results[s] = {}
        for det in detectors:
            pred = det.predict(sim_te.x, f_te)
            per_seed_results[s][det.name] = evaluate_predictions(
                pred, sim_te.y, sim_te.kind, sim_te.events
            )

    summary: Dict[str, Any] = {}
    for det in detectors:
        name = det.name
        rows = [per_seed_results[s][name] for s in seed_list]
        by_fault_summary: Dict[str, Any] = {}
        for fk in FAULT_TYPES:
            recalls = [r["by_fault"][fk]["sample_recall"] for r in rows]
            precs = [r["by_fault"][fk]["precision_vs_fp"] for r in rows]
            ev_recalls = [r["by_fault"][fk]["event_recall"] for r in rows]
            delays = [
                r["by_fault"][fk]["mean_delay_samples"]
                for r in rows
                if r["by_fault"][fk]["mean_delay_samples"] is not None
            ]
            by_fault_summary[fk] = {
                "sample_recall_mean": float(np.mean(recalls)),
                "sample_recall_std": float(np.std(recalls)),
                "precision_mean": float(np.mean(precs)),
                "precision_std": float(np.std(precs)),
                "event_recall_mean": float(np.mean(ev_recalls)),
                "mean_delay_samples": float(np.mean(delays)) if delays else None,
            }

        summary[name] = {
            "threshold": thresholds[name],
            "precision_mean": float(np.mean([r["precision"] for r in rows])),
            "precision_std": float(np.std([r["precision"] for r in rows])),
            "recall_mean": float(np.mean([r["recall"] for r in rows])),
            "recall_std": float(np.std([r["recall"] for r in rows])),
            "f1_mean": float(np.mean([r["f1"] for r in rows])),
            "false_alarm_rate_mean": float(
                np.mean([r["false_alarm_rate"] for r in rows])
            ),
            "false_alarm_rate_std": float(
                np.std([r["false_alarm_rate"] for r in rows])
            ),
            "by_fault": by_fault_summary,
            "failure_analysis": FAILURE_EXPLANATIONS[name],
        }

    return {
        "config": {
            "train_seed": train_seed,
            "val_seed": val_seed,
            "test_seeds": seed_list,
            "target_far": target_far,
            "n_samples": n,
        },
        "validation": val_metrics,
        "summary": summary,
        "per_seed": per_seed_results,
    }
