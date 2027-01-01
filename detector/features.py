"""Strictly causal feature extraction using only past and current samples."""

import numpy as np


def extract_features(
    x: np.ndarray,
    window: int = 20,
    baseline_window: int = 200,
) -> np.ndarray:
    """Compute causal features for each sample t using only x[:t+1].

    Columns returned:
      0: x[t] - median(past baseline window)      [instantaneous deviation]
      1: mean(recent window) - median(past)        [sustained shift]
      2: std(recent window)                        [local volatility]
      3: consecutive identical samples ending at t [0 if x[t] != x[t-1]]
    """
    n = len(x)
    rows = np.empty((n, 4), dtype=float)
    consec = 0

    for i in range(n):
        past = x[max(0, i - baseline_window) : i + 1]
        win = x[max(0, i - window + 1) : i + 1]
        base = float(np.median(past))

        if i > 0 and x[i] == x[i - 1]:
            consec += 1
        else:
            consec = 0

        rows[i, 0] = x[i] - base
        rows[i, 1] = float(np.mean(win)) - base
        rows[i, 2] = float(np.std(win))
        rows[i, 3] = float(consec)

    return rows
