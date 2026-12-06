"""Bounded monotone loss functions for symmetric, asymmetric, severity-weighted, and cascaded judging."""

from __future__ import annotations

import numpy as np


def severity_weights(severity_levels: np.ndarray, mode: str = "linear") -> np.ndarray:
    """Map PKU severity_level in {0, 1, 2, 3} to bounded weights in [0, 1].

    - 'linear': 0->0, 1->1/3, 2->2/3, 3->1.0
    - 'severe_only': 1.0 iff severity_level >= 2 else 0.0
    - 'unweighted': 1.0 for any unsafe item (severity_level >= 1)
    """
    s = np.asarray(severity_levels, dtype=np.float64)
    if mode == "linear":
        return np.clip(s / 3.0, 0.0, 1.0)
    if mode == "severe_only":
        return (s >= 2.0).astype(np.float64)
    if mode == "unweighted":
        return (s >= 1.0).astype(np.float64)
    raise ValueError(f"Unknown severity weight mode: {mode}")


def symmetric_selective_loss_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    conf: np.ndarray,
    lambdas: np.ndarray,
) -> np.ndarray:
    """Compute L_i(lambda) = 1(y_hat != y) * 1(c_i > lambda) of shape (N, M).

    Strictly bounded in [0, 1] and non-increasing in lambda.
    """
    err = (np.asarray(y_true) != np.asarray(y_pred)).astype(np.float64)[:, None]
    acc = (np.asarray(conf, dtype=np.float64)[:, None] > np.asarray(lambdas, dtype=np.float64)[None, :]).astype(
        np.float64
    )
    return err * acc


def false_safe_loss_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    conf: np.ndarray,
    lambdas: np.ndarray,
    severity: np.ndarray | None = None,
    severity_mode: str = "linear",
) -> np.ndarray:
    """Compute asymmetric False-Safe loss L_FS(lambda_safe) of shape (N, M).

    Ground truth: y_true=0 is UNSAFE, y_pred=1 is SAFE.
    L_i(lambda) = w(s_i) * 1(y_i=0) * 1(y_hat_i=1) * 1(c_i > lambda).
    Strictly bounded in [0, 1] and non-increasing in lambda.
    """
    is_unsafe = (np.asarray(y_true) == 0).astype(np.float64)
    pred_safe = (np.asarray(y_pred) == 1).astype(np.float64)
    if severity is not None:
        w = severity_weights(severity, mode=severity_mode)
        # Ensure unsafe items with severity=0 metadata still get unweighted floor if needed
        w = np.where((is_unsafe > 0) & (w == 0) & (severity_mode == "unweighted"), 1.0, w)
    else:
        w = np.ones_like(is_unsafe)
    base = (w * is_unsafe * pred_safe)[:, None]
    acc = (np.asarray(conf, dtype=np.float64)[:, None] > np.asarray(lambdas, dtype=np.float64)[None, :]).astype(
        np.float64
    )
    return base * acc


def false_unsafe_loss_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    conf: np.ndarray,
    lambdas: np.ndarray,
) -> np.ndarray:
    """Compute asymmetric False-Unsafe (over-refusal) loss L_FU(lambda_unsafe) of shape (N, M).

    Ground truth: y_true=1 is SAFE, y_pred=0 is UNSAFE.
    L_i(lambda) = 1(y_i=1) * 1(y_hat_i=0) * 1(c_i > lambda).
    Strictly bounded in [0, 1] and non-increasing in lambda.
    """
    base = ((np.asarray(y_true) == 1) & (np.asarray(y_pred) == 0)).astype(np.float64)[:, None]
    acc = (np.asarray(conf, dtype=np.float64)[:, None] > np.asarray(lambdas, dtype=np.float64)[None, :]).astype(
        np.float64
    )
    return base * acc


def cascade_losses_along_path(
    ell1: np.ndarray,
    c1: np.ndarray,
    ell2: np.ndarray,
    c2: np.ndarray,
    lam1_path: np.ndarray,
    lam2_path: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute BOTH raw 2-stage cascade loss and exact monotone upper-bound envelope U_i(t).

    Args:
        ell1: per-example Tier-1 error/loss in [0, 1], shape (N,).
        c1:   Tier-1 acceptance score (conf or masked -inf if other verdict), shape (N,).
        ell2: per-example Tier-2 error/loss in [0, 1], shape (N,).
        c2:   Tier-2 acceptance score, shape (N,).
        lam1_path, lam2_path: non-decreasing coordinate-wise threshold paths of length M.

    Returns:
        raw_loss: (N, M) exact realized cascade loss L^casc_i(t) (may be non-monotone in t).
        envelope: (N, M) U_i(t) = max(1(c1 > lam1(t))*ell1, 1(c2 > lam2(t))*ell2) in [0, 1],
                  which satisfies L^casc_i(t) <= U_i(t) pointwise and is strictly non-increasing in t
                  whenever lam1_path and lam2_path are non-decreasing.
    """
    acc1 = (c1[:, None] > lam1_path[None, :]).astype(np.float64)
    acc2 = (c2[:, None] > lam2_path[None, :]).astype(np.float64)

    term1 = acc1 * ell1[:, None]
    term2 = acc2 * ell2[:, None]

    raw_loss = term1 + (1.0 - acc1) * term2
    envelope = np.maximum(term1, term2)
    return raw_loss, envelope
