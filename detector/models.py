"""Fault detector implementations: Z-Score, Isolation Forest, and Rule-Based Checks."""

from abc import ABC, abstractmethod
import numpy as np
from sklearn.ensemble import IsolationForest


class BaseDetector(ABC):
    """Abstract base class for causal fault detectors."""

    name: str = "base"

    def __init__(self) -> None:
        self.threshold: float = 0.0

    @abstractmethod
    def fit(self, x: np.ndarray, features: np.ndarray, y: np.ndarray) -> "BaseDetector":
        """Fit detector parameters on normal (y == 0) training samples."""

    @abstractmethod
    def score(self, x: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Compute continuous anomaly score for each sample (higher = more anomalous)."""

    def calibrate(
        self,
        x_val: np.ndarray,
        features_val: np.ndarray,
        y_val: np.ndarray,
        target_far: float = 0.01,
    ) -> float:
        """Set decision threshold on normal validation samples to hit target_far."""
        val_scores = self.score(x_val, features_val)
        normal_scores = val_scores[y_val == 0]
        self.threshold = float(np.quantile(normal_scores, 1.0 - target_far))
        return self.threshold

    def predict(self, x: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Return boolean anomaly predictions using the calibrated threshold."""
        return self.score(x, features) > self.threshold


class ZScoreDetector(BaseDetector):
    """Baseline univariate z-score on instantaneous deviation from rolling median."""

    name = "z-score"

    def __init__(self) -> None:
        super().__init__()
        self.mu: float = 0.0
        self.sd: float = 1.0

    def fit(self, x: np.ndarray, features: np.ndarray, y: np.ndarray) -> "ZScoreDetector":
        normal_f0 = features[y == 0, 0]
        self.mu = float(np.mean(normal_f0))
        self.sd = float(np.std(normal_f0)) or 1.0
        return self

    def score(self, x: np.ndarray, features: np.ndarray) -> np.ndarray:
        return np.abs((features[:, 0] - self.mu) / self.sd)


class IsolationForestDetector(BaseDetector):
    """Unsupervised Isolation Forest trained on 3D causal features of normal data."""

    name = "Isolation Forest"

    def __init__(self, n_estimators: int = 200, random_state: int = 0) -> None:
        super().__init__()
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.forest: IsolationForest | None = None

    def fit(
        self, x: np.ndarray, features: np.ndarray, y: np.ndarray
    ) -> "IsolationForestDetector":
        self.forest = IsolationForest(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        ).fit(features[y == 0, :3])
        return self

    def score(self, x: np.ndarray, features: np.ndarray) -> np.ndarray:
        if self.forest is None:
            raise RuntimeError("IsolationForestDetector must be fitted before scoring.")
        return -self.forest.score_samples(features[:, :3])


class RuleBasedDetector(BaseDetector):
    """Three physics-style causal checks: sudden jump, sustained shift, frozen value."""

    name = "Rule-based checks"

    def __init__(self, frozen_run_length: int = 2) -> None:
        super().__init__()
        self.frozen_run_length = frozen_run_length
        self.mu0: float = 0.0
        self.sd0: float = 1.0
        self.mu1: float = 0.0
        self.sd1: float = 1.0

    def fit(
        self, x: np.ndarray, features: np.ndarray, y: np.ndarray
    ) -> "RuleBasedDetector":
        normal = features[y == 0]
        self.mu0 = float(np.mean(normal[:, 0]))
        self.sd0 = float(np.std(normal[:, 0])) or 1.0
        self.mu1 = float(np.mean(normal[:, 1]))
        self.sd1 = float(np.std(normal[:, 1])) or 1.0
        return self

    def score(self, x: np.ndarray, features: np.ndarray) -> np.ndarray:
        jump = np.abs((features[:, 0] - self.mu0) / self.sd0)
        shift = np.abs((features[:, 1] - self.mu1) / self.sd1)
        frozen = features[:, 3] >= self.frozen_run_length
        return np.where(frozen, 1e6, np.maximum(jump, shift))
