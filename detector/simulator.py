"""Simulated sensor telemetry with spikes, slow drifts, and stuck values."""

from dataclasses import dataclass
from typing import List
import numpy as np


FAULT_TYPES = ("spike", "drift", "stuck")


@dataclass
class FaultEvent:
    """Represents a single injected fault segment in the simulated signal."""

    kind: str
    start: int
    end: int  # exclusive


@dataclass
class SimulationResult:
    """Container for simulated sensor signal and ground-truth labels."""

    seed: int
    x: np.ndarray
    y: np.ndarray
    kind: np.ndarray
    events: List[FaultEvent]


def simulate(seed: int, n: int = 6000, noise_std: float = 1.0) -> SimulationResult:
    """Simulate a noisy sinusoidal detector channel with periodic faults.

    Baseline: 50 + 2 * sin(t / 300) + Normal(0, noise_std).
    Faults are injected every 450 samples starting at index 400:
      - spike: length 5, instantaneous +8 offset
      - drift: length 120, linear ramp from 0 to +6
      - stuck: length 80, frozen at the initial fault-start sample value
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    x = 50.0 + 2.0 * np.sin(t / 300.0) + rng.normal(0.0, noise_std, n)
    y = np.zeros(n, dtype=int)
    kind = np.full(n, "", dtype=object)
    events: List[FaultEvent] = []

    durations = {"spike": 5, "drift": 120, "stuck": 80}
    for i, start in enumerate(range(400, n - 200, 450)):
        fault_kind = FAULT_TYPES[i % 3]
        length = durations[fault_kind]
        end = start + length

        if fault_kind == "spike":
            x[start:end] += 8.0
        elif fault_kind == "drift":
            x[start:end] += np.linspace(0.0, 6.0, length)
        elif fault_kind == "stuck":
            x[start:end] = x[start]

        y[start:end] = 1
        kind[start:end] = fault_kind
        events.append(FaultEvent(kind=fault_kind, start=start, end=end))

    return SimulationResult(seed=seed, x=x, y=y, kind=kind, events=events)
