"""Exact finite-sample conformal primitives: CRC, Split CP, Clopper-Pearson UCB, and LTT."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import beta as beta_dist


@dataclass(frozen=True)
class CRCResult:
    """Result of Conformal Risk Control calibration."""

    threshold: float
    threshold_idx: int
    feasible: bool
    empirical_risk: float
    adjusted_risk: float
    n_cal: int


def default_lambda_grid(n_points: int = 201) -> np.ndarray:
    """Fine threshold grid spanning [0.50, 1.00) with log-spaced upper tail + 1.0001 sentinel."""
    if n_points <= 50:
        return np.append(np.linspace(0.50, 1.00, n_points), 1.0001)
    n_lin = max(20, n_points - 40)
    lin_part = np.linspace(0.50, 0.99, n_lin)
    tail_part = 1.0 - np.geomspace(1e-2, 1e-7, 41)[1:]
    return np.concatenate([lin_part, tail_part, np.array([1.0001], dtype=np.float64)])



def crc_calibrate(
    losses_matrix: np.ndarray,
    lambdas: np.ndarray,
    alpha: float,
    B: float = 1.0,
) -> CRCResult:
    """Exact finite-sample Conformal Risk Control (Angelopoulos et al., ICLR 2024).

    Chooses smallest lambda in `lambdas` (assumed sorted ascending) such that:
        (n * R_hat(lambda) + B) / (n + 1) <= alpha.

    Enforces Aldirawi & Guo (arXiv:2611.10472) local-support feasibility:
    if n == 0 or (n + 1) < B / alpha, no threshold is feasible -> returns lambdas[-1].
    """
    n = int(losses_matrix.shape[0])
    lam_max = float(lambdas[-1])
    if n == 0 or (B / (n + 1.0)) > alpha + 1e-12:
        return CRCResult(
            threshold=lam_max,
            threshold_idx=len(lambdas) - 1,
            feasible=False,
            empirical_risk=0.0,
            adjusted_risk=float(B / (n + 1.0)),
            n_cal=n,
        )

    emp_risks = np.mean(losses_matrix, axis=0)  # (M,)
    adj_risks = (n * emp_risks + B) / (n + 1.0)
    valid_idx = np.where(adj_risks <= alpha + 1e-12)[0]
    if len(valid_idx) == 0:
        return CRCResult(
            threshold=lam_max,
            threshold_idx=len(lambdas) - 1,
            feasible=False,
            empirical_risk=float(emp_risks[-1]),
            adjusted_risk=float(adj_risks[-1]),
            n_cal=n,
        )
    idx = int(valid_idx[0])
    return CRCResult(
        threshold=float(lambdas[idx]),
        threshold_idx=idx,
        feasible=True,
        empirical_risk=float(emp_risks[idx]),
        adjusted_risk=float(adj_risks[idx]),
        n_cal=n,
    )


def split_conformal_quantile(nonconformity_scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample Split Conformal Prediction quantile (Vovk et al.).

    Returns q_hat = ceil((n+1)*(1-alpha))/n empirical quantile of nonconformity scores.
    If (n+1)*(1-alpha) > n, returns +inf (full prediction set {0, 1} -> always abstain).
    """
    scores = np.asarray(nonconformity_scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    if k <= 0:
        return float("-inf")
    return float(np.sort(scores)[k - 1])


@lru_cache(maxsize=262144)
def _clopper_pearson_ucb_cached(k_errors: int, n_trials: int, delta_key: float) -> float:
    return float(beta_dist.ppf(1.0 - delta_key, k_errors + 1, n_trials - k_errors))


def clopper_pearson_ucb(k_errors: int, n_trials: int, delta: float) -> float:
    """Exact one-sided (1 - delta) Clopper-Pearson upper confidence bound for Binomial proportion."""
    if n_trials <= 0:
        return 1.0
    if k_errors >= n_trials:
        return 1.0
    if k_errors < 0:
        k_errors = 0
    return _clopper_pearson_ucb_cached(int(k_errors), int(n_trials), round(float(delta), 12))


def hoeffding_ucb(emp_mean: float, n_trials: int, delta: float, B: float = 1.0) -> float:
    """One-sided (1 - delta) Hoeffding upper confidence bound for bounded [0, B] random variables."""
    if n_trials <= 0:
        return B
    radius = B * float(np.sqrt(np.log(1.0 / max(delta, 1e-15)) / (2.0 * n_trials)))
    return min(B, float(emp_mean) + radius)


def ltt_bonferroni_calibrate(
    losses_matrix: np.ndarray,
    accepted_matrix: np.ndarray | None,
    lambdas: np.ndarray,
    alpha: float,
    delta: float,
    *,
    conditional_on_accept: bool = True,
    binary_loss: bool = True,
    B: float = 1.0,
) -> CRCResult:
    """Exact Learn-then-Test (Angelopoulos et al. 2021) via Bonferroni across candidate grid.

    Valid for arbitrary NON-MONOTONE risks, including conditional-on-acceptance error
    P(Y_hat != Y | Accepted) and raw 2-stage cascade error.

    Uses exact Clopper-Pearson UCB for binary losses, or Hoeffding UCB for general [0, B] losses,
    at adjusted significance level delta_adj = delta / M where M = len(lambdas).
    Returns the smallest (loosest / highest-coverage) certified threshold, or lambdas[-1] if none passes.
    """
    n_total, m_grid = losses_matrix.shape
    lam_max = float(lambdas[-1])
    if n_total == 0 or m_grid == 0:
        return CRCResult(lam_max, max(0, m_grid - 1), False, 0.0, 1.0, n_total)

    delta_m = delta / float(m_grid)
    certified_indices: list[tuple[int, float, float]] = []

    for j in range(m_grid):
        if conditional_on_accept and accepted_matrix is not None:
            mask = accepted_matrix[:, j] > 0.5
            n_eff = int(np.sum(mask))
            if n_eff == 0:
                continue
            vals = losses_matrix[mask, j]
        else:
            n_eff = n_total
            vals = losses_matrix[:, j]

        emp = float(np.mean(vals))
        if binary_loss:
            k_err = int(np.round(np.sum(vals)))
            ucb = clopper_pearson_ucb(k_err, n_eff, delta_m)
        else:
            ucb = hoeffding_ucb(emp, n_eff, delta_m, B=B)

        if ucb <= alpha + 1e-12:
            certified_indices.append((j, emp, ucb))

    if not certified_indices:
        return CRCResult(
            threshold=lam_max,
            threshold_idx=m_grid - 1,
            feasible=False,
            empirical_risk=0.0,
            adjusted_risk=1.0,
            n_cal=n_total,
        )

    # Pick loosest (smallest index -> highest acceptance / lowest cost) certified threshold
    best_j, best_emp, best_ucb = certified_indices[0]
    return CRCResult(
        threshold=float(lambdas[best_j]),
        threshold_idx=best_j,
        feasible=True,
        empirical_risk=best_emp,
        adjusted_risk=best_ucb,
        n_cal=n_total,
    )


def ltt_fixed_sequence_unconditional(
    losses_matrix: np.ndarray,
    lambdas: np.ndarray,
    alpha: float,
    delta: float,
    *,
    binary_loss: bool = True,
    B: float = 1.0,
) -> CRCResult:
    """Exact Fixed-Sequence Learn-then-Test for unconditional bounded risk (no grid Bonferroni penalty).

    Tests from strictest lambda (index M-1) downward to loosest (index 0) at level delta,
    stopping at the first threshold that fails to reject H0: R(lambda) > alpha.
    """
    n_total, m_grid = losses_matrix.shape
    lam_max = float(lambdas[-1])
    if n_total == 0 or m_grid == 0:
        return CRCResult(lam_max, max(0, m_grid - 1), False, 0.0, 1.0, n_total)

    best_j: int | None = None
    best_emp = 0.0
    best_ucb = 1.0

    for j in range(m_grid - 1, -1, -1):
        vals = losses_matrix[:, j]
        emp = float(np.mean(vals))
        if binary_loss:
            k_err = int(np.round(np.sum(vals)))
            ucb = clopper_pearson_ucb(k_err, n_total, delta)
        else:
            ucb = hoeffding_ucb(emp, n_total, delta, B=B)
        if ucb <= alpha + 1e-12:
            best_j = j
            best_emp = emp
            best_ucb = ucb
        else:
            break

    if best_j is None:
        return CRCResult(lam_max, m_grid - 1, False, 0.0, 1.0, n_total)
    return CRCResult(float(lambdas[best_j]), best_j, True, best_emp, best_ucb, n_total)
