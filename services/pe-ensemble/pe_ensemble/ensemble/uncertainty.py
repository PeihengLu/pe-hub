"""Uncertainty from a deep ensemble of independently trained members.

A deep ensemble is several weight sets of one model. The point prediction is
their mean. Epistemic uncertainty is the sample standard deviation across
members (Lakshminarayanan et al., 2017): disagreement among runs trained apart,
typically with different seeds.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.stats import spearmanr


def member_mean_and_std(predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row mean and sample standard deviation across members.

    ``predictions`` has shape ``(n_samples, n_members)`` with at least two
    members. The standard deviation uses ``ddof=1``.
    """
    preds = np.asarray(predictions, dtype=float)
    if preds.ndim != 2:
        raise ValueError("predictions must be a 2D array (n_samples, n_members)")
    if preds.shape[1] < 2:
        raise ValueError("Deep ensemble uncertainty needs at least two members")
    mean = np.mean(preds, axis=1)
    std = np.std(preds, axis=1, ddof=1)
    return mean, std


def _finite_float(value: float) -> Optional[float]:
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _spearman(left: np.ndarray, right: np.ndarray) -> Optional[float]:
    if left.size < 2 or float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return None
    result = spearmanr(left, right)
    statistic = getattr(result, "statistic", None)
    if statistic is None:
        statistic = result[0]
    return _finite_float(float(statistic))


def uncertainty_summary(
    y_true: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> Dict[str, Any]:
    """Summarize how member disagreement relates to absolute error.

    ``coverage_1std`` / ``coverage_2std`` are the fraction of finite rows whose
    absolute error falls within 1 or 2 member standard deviations. That treats
    member disagreement as the error scale; it is a diagnostic, not a
    guaranteed interval.
    """
    y = np.asarray(y_true, dtype=float).reshape(-1)
    mu = np.asarray(mean, dtype=float).reshape(-1)
    sigma = np.asarray(std, dtype=float).reshape(-1)
    if not (y.shape == mu.shape == sigma.shape):
        raise ValueError("y_true, mean, and std must have the same length")

    error = np.abs(y - mu)
    finite = np.isfinite(error) & np.isfinite(sigma)
    finite_std = sigma[np.isfinite(sigma)]

    def coverage(scale: float) -> Optional[float]:
        if not np.any(finite):
            return None
        inside = error[finite] <= scale * sigma[finite]
        return float(np.mean(inside))

    return {
        "statistic": "member_std",
        "mean_std": _finite_float(float(np.mean(finite_std))) if finite_std.size else None,
        "median_std": _finite_float(float(np.median(finite_std))) if finite_std.size else None,
        "abs_error_spearman": _spearman(error[finite], sigma[finite]) if np.any(finite) else None,
        "coverage_1std": coverage(1.0),
        "coverage_2std": coverage(2.0),
    }
