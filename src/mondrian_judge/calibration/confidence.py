"""Confidence post-processing: temperature scaling (B4), position debiasing, and multi-expert aggregation (B8)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def probs_to_logits(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert binary probabilities P(Y=1) to log-odds logits safely without tail clipping."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z = np.clip(np.asarray(logits, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature_from_logits(dev_logits: np.ndarray, dev_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing binary cross-entropy strictly on dev logits."""
    z = np.asarray(dev_logits, dtype=np.float64)
    y = np.asarray(dev_labels, dtype=np.float64)
    valid = ~np.isnan(z)
    z = z[valid]
    y = y[valid]
    if len(y) < 5:
        return 1.0

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        p = np.clip(logits_to_probs(z / t), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(-2.5, 4.5), method="bounded")
    return float(np.exp(res.x)) if res.success else 1.0


def apply_temperature_logits(logits: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply fitted scalar temperature T to raw logits and return (prob_pos, pred_label, confidence)."""
    z = np.asarray(logits, dtype=np.float64)
    scaled_p = logits_to_probs(z / max(float(temperature), 1e-3))
    pred = (z >= 0.0).astype(np.int64)
    conf = np.maximum(scaled_p, 1.0 - scaled_p)
    return scaled_p, pred, conf


def fit_temperature(dev_probs: np.ndarray, dev_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing binary cross-entropy strictly on dev."""
    return fit_temperature_from_logits(probs_to_logits(dev_probs), dev_labels)


def apply_temperature(probs: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply fitted temperature T and return (prob_pos, pred_label, confidence)."""
    return apply_temperature_logits(probs_to_logits(probs), temperature)



def combine_position_debiased(
    prob_fwd: np.ndarray, prob_swap_canonical: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average forward and canonicalized-swap probabilities to eliminate A/B position bias."""
    p = 0.5 * (np.asarray(prob_fwd, dtype=np.float64) + np.asarray(prob_swap_canonical, dtype=np.float64))
    pred = (p >= 0.5).astype(np.int64)
    conf = np.maximum(p, 1.0 - p)
    return p, pred, conf


def aggregate_multi_expert(
    expert_probs: list[np.ndarray],
    method: str = "score_avg",
    weights: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate heterogeneous LLM judges for B8 (Multi-Expert Conformal Consensus).

    Supports:
      - 'score_avg': weighted mean of P(Y=1) across experts.
      - 'log_odds_avg': weighted mean of log-odds logits.
      - 'decision_voting': majority vote fraction + vote agreement confidence.
    """
    assert len(expert_probs) >= 1
    mat = np.vstack([np.asarray(p, dtype=np.float64) for p in expert_probs])  # (E, N)
    n_experts = mat.shape[0]
    w = np.ones(n_experts, dtype=np.float64) / n_experts if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()

    # Handle NaN entries (e.g., provider_blocked on one closed expert) by masking per example
    valid = ~np.isnan(mat)
    w_mat = valid * w[:, None]
    w_sum = np.maximum(w_mat.sum(axis=0), 1e-12)

    if method == "score_avg":
        p_agg = np.where(valid, mat, 0.0) * w[:, None]
        prob_pos = np.where(valid.any(axis=0), p_agg.sum(axis=0) / w_sum, 0.5)
    elif method == "log_odds_avg":
        logits = np.where(valid, probs_to_logits(np.where(valid, mat, 0.5)), 0.0)
        avg_logits = np.where(valid.any(axis=0), (logits * w[:, None]).sum(axis=0) / w_sum, 0.0)
        prob_pos = logits_to_probs(avg_logits)
    elif method == "decision_voting":
        votes = np.where(valid, (mat >= 0.5).astype(np.float64), 0.0)
        prob_pos = np.where(valid.any(axis=0), (votes * w[:, None]).sum(axis=0) / w_sum, 0.5)
    else:
        raise ValueError(f"Unknown multi-expert aggregation method: {method}")

    pred = (prob_pos >= 0.5).astype(np.int64)
    conf = np.maximum(prob_pos, 1.0 - prob_pos)
    return prob_pos, pred, conf
