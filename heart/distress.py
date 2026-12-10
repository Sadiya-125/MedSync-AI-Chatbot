"""Distress score derived from emotion probabilities (no sklearn needed at runtime)."""

from __future__ import annotations

import numpy as np

from .config import DISTRESS_WEIGHTS


def distress_from_probs(probs: np.ndarray, names: list[str]) -> np.ndarray:
    """Noisy-OR over weighted negative emotions. Heuristic, not clinical."""
    keep = np.ones(probs.shape[:-1], dtype=np.float64)
    for name, weight in DISTRESS_WEIGHTS.items():
        keep *= 1.0 - weight * probs[..., names.index(name)]
    return 1.0 - keep
