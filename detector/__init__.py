"""Causal fault detection package for simulated detector channels."""

from detector.simulator import FaultEvent, SimulationResult, simulate
from detector.features import extract_features
from detector.models import (
    BaseDetector,
    IsolationForestDetector,
    RuleBasedDetector,
    ZScoreDetector,
)
from detector.evaluate import (
    evaluate_predictions,
    run_benchmark,
    FAILURE_EXPLANATIONS,
)

__all__ = [
    "FaultEvent",
    "SimulationResult",
    "simulate",
    "extract_features",
    "BaseDetector",
    "ZScoreDetector",
    "IsolationForestDetector",
    "RuleBasedDetector",
    "evaluate_predictions",
    "run_benchmark",
    "FAILURE_EXPLANATIONS",
]
