"""Media carryover (geometric adstock) and diminishing-returns (Hill saturation) transforms."""

from __future__ import annotations

import numpy as np


def geometric_adstock(spend: np.ndarray, decay: float, normalize: bool = False) -> np.ndarray:
    """Apply geometric carryover: x_adj[t] = spend[t] + decay * x_adj[t - 1]."""
    if not 0.0 <= decay < 1.0:
        raise ValueError(f"decay must be in [0, 1), got {decay}")
    arr = np.asarray(spend, dtype=float)
    out = np.zeros_like(arr)
    running = 0.0
    for i, val in enumerate(arr):
        running = float(val) + decay * running
        out[i] = running
    if normalize and decay > 0.0:
        out = out * (1.0 - decay)
    return out


def hill_saturation(x: np.ndarray, half_saturation: float, slope: float = 1.5) -> np.ndarray:
    """Apply Hill saturation: x^s / (x^s + k^s) in [0, 1)."""
    if half_saturation <= 0.0:
        raise ValueError("half_saturation must be > 0")
    if slope <= 0.0:
        raise ValueError("slope must be > 0")
    arr = np.maximum(np.asarray(x, dtype=float), 0.0)
    num = np.power(arr, slope)
    den = num + np.power(half_saturation, slope)
    return np.where(den > 0.0, num / den, 0.0)
