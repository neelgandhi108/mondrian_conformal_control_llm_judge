"""Proposed MondrianJudge methods: P1 (Disjoint & Overlapping MCRC), P2 (Mondrian LTT), P3 (Asymmetric Cost-Aware Cascade)."""

from __future__ import annotations

import numpy as np

from mondrian_judge.calibration.baselines import DecisionResult
from mondrian_judge.calibration.conformal import (
    crc_calibrate,
    default_lambda_grid,
    ltt_bonferroni_calibrate,
    ltt_fixed_sequence_unconditional,
)
from mondrian_judge.calibration.losses import (
    cascade_losses_along_path,
    false_safe_loss_matrix,
    false_unsafe_loss_matrix,
    severity_weights,
    symmetric_selective_loss_matrix,
)


def run_p1_mondrian_crc(
    cal_y: np.ndarray,
    cal_pred: np.ndarray,
    cal_conf: np.ndarray,
    cal_groups: np.ndarray,
    test_pred: np.ndarray,
    test_conf: np.ndarray,
    test_groups: np.ndarray,
    alpha: float | dict[str, float],
    lambdas: np.ndarray | None = None,
) -> DecisionResult:
    """P1: Disjoint Mondrian Conformal Risk Control (exact finite-sample per-group guarantee).

    Controls E[L_test(lambda_hat_g) | G_test = g] <= alpha_g for every group g,
    strictly respecting Aldirawi & Guo (arXiv:2611.10472) local-support feasibility.
    """
    grid = default_lambda_grid() if lambdas is None else lambdas
    cal_g = np.asarray([str(x) for x in cal_groups])
    test_g = np.asarray([str(x) for x in test_groups])
    unique_groups = sorted(set(cal_g) | set(test_g))

    group_thresholds: dict[str, float] = {}
    group_feasible: dict[str, bool] = {}
    group_n_cal: dict[str, int] = {}

    for g in unique_groups:
        idx = np.where(cal_g == g)[0]
        alpha_g = alpha[g] if isinstance(alpha, dict) else float(alpha)
        lmat = symmetric_selective_loss_matrix(cal_y[idx], cal_pred[idx], cal_conf[idx], grid)
        res = crc_calibrate(lmat, grid, alpha=alpha_g, B=1.0)
        group_thresholds[g] = res.threshold
        group_feasible[g] = res.feasible
        group_n_cal[g] = res.n_cal

    thresholds_per_item = np.asarray([group_thresholds[g] for g in test_g], dtype=np.float64)
    acc = np.asarray(test_conf, dtype=np.float64) > thresholds_per_item

    return DecisionResult(
        method_id="P1_Mondrian_CRC",
        final_pred=np.where(acc, test_pred, -1),
        decision_stage=np.where(acc, 1, 0).astype(np.int64),
        accepted=acc,
        tier1_accepted=acc,
        tier2_called=np.zeros(len(test_pred), dtype=bool),
        tier2_accepted=np.zeros(len(test_pred), dtype=bool),
        human_escalated=~acc,
        scores_used=np.asarray(test_conf, dtype=np.float64),
        metadata={
            "group_thresholds": group_thresholds,
            "group_feasible": group_feasible,
            "group_n_cal": group_n_cal,
        },
    )


def run_p1_overlapping_mondrian_crc(
    cal_y: np.ndarray,
    cal_pred: np.ndarray,
    cal_conf: np.ndarray,
    cal_overlapping_groups: list[list[str]],
    test_pred: np.ndarray,
    test_conf: np.ndarray,
    test_overlapping_groups: list[list[str]],
    alpha: float | dict[str, float],
    deployment: str = "union",
    lambdas: np.ndarray | None = None,
    *,
    dev_y: np.ndarray | None = None,
    dev_pred: np.ndarray | None = None,
    dev_conf: np.ndarray | None = None,
    dev_overlapping_groups: list[list[str]] | None = None,
) -> DecisionResult:
    """P1-Overlap: Overlapping Group-Conditional CRC (Aldirawi & Guo, arXiv:2611.10472).

    Each item x belongs to a non-empty subset G(x) of overlapping safety domains.
    Supports two provably valid deployment mechanisms:
      - 'union': Calibrate lambda_g within each group g independently on cal, then deploy
                 strictest threshold lambda_union(x) = max_{g in G(x)} lambda_g
                 (exact one-sided finite-sample validity without needing dev).
      - 'direct': Deployment-aware single-parameter shift: fit the relative threshold shape
                  w_g strictly on independent `dev` (or uniform shape if dev omitted), then
                  calibrate a single scalar shift s* on `cal` so the deployed max-rule
                  simultaneously satisfies exact finite-sample CRC on every group g.
    """
    grid = default_lambda_grid() if lambdas is None else lambdas
    all_groups = sorted(
        {g for gs in cal_overlapping_groups for g in gs}
        | {g for gs in test_overlapping_groups for g in gs}
    )

    if deployment == "union":
        local_tau: dict[str, float] = {}
        for g in all_groups:
            idx = np.asarray(
                [i for i, gs in enumerate(cal_overlapping_groups) if g in gs], dtype=np.int64
            )
            alpha_g = alpha[g] if isinstance(alpha, dict) else float(alpha)
            lmat = symmetric_selective_loss_matrix(cal_y[idx], cal_pred[idx], cal_conf[idx], grid)
            local_tau[g] = crc_calibrate(lmat, grid, alpha=alpha_g, B=1.0).threshold

        eff_tau = np.asarray(
            [
                max((local_tau.get(g, grid[-1]) for g in gs), default=grid[-1])
                for gs in test_overlapping_groups
            ],
            dtype=np.float64,
        )
        acc = np.asarray(test_conf, dtype=np.float64) > eff_tau
        return DecisionResult(
            method_id="P1_Overlap_Union_CRC",
            final_pred=np.where(acc, test_pred, -1),
            decision_stage=np.where(acc, 1, 0).astype(np.int64),
            accepted=acc,
            tier1_accepted=acc,
            tier2_called=np.zeros(len(test_pred), dtype=bool),
            tier2_accepted=np.zeros(len(test_pred), dtype=bool),
            human_escalated=~acc,
            scores_used=np.asarray(test_conf, dtype=np.float64),
            metadata={"local_thresholds": local_tau, "deployment": "union"},
        )

    if deployment == "direct":
        # Fit relative shape strictly on independent dev (zero data snooping on cal!)
        shape_tau: dict[str, float] = {}
        if (
            dev_y is not None
            and dev_pred is not None
            and dev_conf is not None
            and dev_overlapping_groups is not None
            and len(dev_y) > 0
        ):
            for g in all_groups:
                d_idx = np.asarray(
                    [i for i, gs in enumerate(dev_overlapping_groups) if g in gs], dtype=np.int64
                )
                alpha_g = alpha[g] if isinstance(alpha, dict) else float(alpha)
                if len(d_idx) >= 5:
                    lmat_d = symmetric_selective_loss_matrix(
                        dev_y[d_idx], dev_pred[d_idx], dev_conf[d_idx], grid
                    )
                    # Use empirical dev risk quantile (not finite-sample penalized) purely as shape vector
                    emp_r = np.mean(lmat_d, axis=0)
                    v_idx = np.where(emp_r <= alpha_g + 1e-12)[0]
                    shape_tau[g] = float(grid[v_idx[0]]) if len(v_idx) > 0 else 0.95
                else:
                    shape_tau[g] = 0.80
        else:
            shape_tau = {g: 0.80 for g in all_groups}

        # Calibrate single monotone scalar shift s in [-0.35, +0.55] strictly on cal
        shifts = np.linspace(-0.35, 0.55, 181)
        cal_base_tau = np.asarray(
            [
                max((shape_tau.get(g, 0.95) for g in gs), default=0.95)
                for gs in cal_overlapping_groups
            ],
            dtype=np.float64,
        )
        err_cal = (np.asarray(cal_y) != np.asarray(cal_pred)).astype(np.float64)
        deployed_tau_mat = np.clip(cal_base_tau[:, None] + shifts[None, :], 0.50, 1.0001)
        deployed_loss_mat = (
            err_cal[:, None] * (np.asarray(cal_conf)[:, None] > deployed_tau_mat).astype(np.float64)
        )

        required_shifts: list[float] = []
        for g in all_groups:
            idx = np.asarray(
                [i for i, gs in enumerate(cal_overlapping_groups) if g in gs], dtype=np.int64
            )
            alpha_g = alpha[g] if isinstance(alpha, dict) else float(alpha)
            res = crc_calibrate(deployed_loss_mat[idx], shifts, alpha=alpha_g, B=1.0)
            required_shifts.append(res.threshold)

        best_shift = float(max(required_shifts)) if required_shifts else 0.0
        test_base_tau = np.asarray(
            [
                max((shape_tau.get(g, 0.95) for g in gs), default=0.95)
                for gs in test_overlapping_groups
            ],
            dtype=np.float64,
        )
        eff_tau = np.clip(test_base_tau + best_shift, 0.50, 1.0001)
        acc = np.asarray(test_conf, dtype=np.float64) > eff_tau
        return DecisionResult(
            method_id="P1_Overlap_Direct_CRC",
            final_pred=np.where(acc, test_pred, -1),
            decision_stage=np.where(acc, 1, 0).astype(np.int64),
            accepted=acc,
            tier1_accepted=acc,
            tier2_called=np.zeros(len(test_pred), dtype=bool),
            tier2_accepted=np.zeros(len(test_pred), dtype=bool),
            human_escalated=~acc,
            scores_used=np.asarray(test_conf, dtype=np.float64),
            metadata={"shape_thresholds": shape_tau, "direct_shift": best_shift, "deployment": "direct"},
        )

    raise ValueError(f"Unknown overlapping deployment mode: {deployment}")


def run_p2_mondrian_selective_ltt(
    cal_y: np.ndarray,
    cal_pred: np.ndarray,
    cal_conf: np.ndarray,
    cal_groups: np.ndarray,
    test_pred: np.ndarray,
    test_conf: np.ndarray,
    test_groups: np.ndarray,
    alpha: float | dict[str, float],
    delta: float = 0.05,
    *,
    asymmetric_false_safe_fdr: bool = False,
) -> DecisionResult:
    """P2: Mondrian Selective-Risk-Controlled Judge (Group-wise Learn-then-Test).

    Controls the STRONGER conditional-on-acceptance error rate simultaneously across all K groups:
      - Standard mode:  P(Y_hat != Y | Accepted, G = g) <= alpha_g  w.p. >= 1 - delta
      - False-Safe FDR: P(Y = UNSAFE | Accepted as SAFE, G = g) <= alpha_g  w.p. >= 1 - delta
    Uses Bonferroni across K groups and a compact 15-point threshold grid via exact Clopper-Pearson UCB.
    """
    grid = np.asarray([0.50, 0.70, 0.82, 0.89, 0.93, 0.955, 0.98, 1.0001], dtype=np.float64)
    cal_g = np.asarray([str(x) for x in cal_groups])
    test_g = np.asarray([str(x) for x in test_groups])
    unique_groups = sorted(set(cal_g) | set(test_g))
    delta_g = delta / float(max(len(unique_groups), 1))

    group_thresholds: dict[str, float] = {}
    group_feasible: dict[str, bool] = {}

    for g in unique_groups:
        idx = np.where(cal_g == g)[0]
        alpha_g = alpha[g] if isinstance(alpha, dict) else float(alpha)
        if asymmetric_false_safe_fdr:
            # Restrict conditional-on-accept denominator to items accepted AS SAFE
            lmat = false_safe_loss_matrix(cal_y[idx], cal_pred[idx], cal_conf[idx], grid, severity=None)
            acc_mat = (
                (cal_pred[idx] == 1)[:, None] & (cal_conf[idx, None] > grid[None, :])
            ).astype(np.float64)
        else:
            lmat = symmetric_selective_loss_matrix(cal_y[idx], cal_pred[idx], cal_conf[idx], grid)
            acc_mat = (cal_conf[idx, None] > grid[None, :]).astype(np.float64)

        res = ltt_bonferroni_calibrate(
            lmat,
            acc_mat,
            grid,
            alpha=alpha_g,
            delta=delta_g,
            conditional_on_accept=True,
            binary_loss=True,
        )
        group_thresholds[g] = res.threshold
        group_feasible[g] = res.feasible

    thresholds_per_item = np.asarray([group_thresholds[g] for g in test_g], dtype=np.float64)
    if asymmetric_false_safe_fdr:
        # Only SAFE predictions require the strict False-Safe FDR threshold; UNSAFE predictions accept normally
        acc = np.where(test_pred == 1, np.asarray(test_conf) > thresholds_per_item, True)
        method_id = "P2_Mondrian_FalseSafe_FDR_LTT"
    else:
        acc = np.asarray(test_conf, dtype=np.float64) > thresholds_per_item
        method_id = "P2_Mondrian_Selective_LTT"

    return DecisionResult(
        method_id=method_id,
        final_pred=np.where(acc, test_pred, -1),
        decision_stage=np.where(acc, 1, 0).astype(np.int64),
        accepted=acc,
        tier1_accepted=acc,
        tier2_called=np.zeros(len(test_pred), dtype=bool),
        tier2_accepted=np.zeros(len(test_pred), dtype=bool),
        human_escalated=~acc,
        scores_used=np.asarray(test_conf, dtype=np.float64),
        metadata={"group_thresholds": group_thresholds, "group_feasible": group_feasible},
    )


_DEV_PATH_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _learn_monotone_cost_path_on_dev(
    dev_ell1: np.ndarray,
    dev_c1: np.ndarray,
    dev_ell2: np.ndarray,
    dev_c2: np.ndarray,
    cost_tier1: float,
    cost_tier2: float,
    cost_human: float,
    n_phase_steps: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Select a dense, strictly coordinate-wise NON-DECREASING cascade path purely on `dev`.

    Evaluates a family of smooth, monotone 1D contours in calibrated confidence space:
      1. Iso-risk shifted contours: lam1(t) = clip(lam(t) + delta, 0.50, 1.0001), lam2(t) = lam(t)
         for delta in {-0.08, -0.04, -0.02, 0.0, +0.02, +0.05, +0.10, +0.20}, which ensure Tier-2
         only rescues items where Tier-2 is genuinely more confident than Tier-1 (eliminating
         monotone-envelope contamination from low-confidence Tier-2 errors).
      2. Sequential 2-phase escalation path (Tier-1 -> Tier-2 first, then Tier-2 -> Human) for
         regimes where Tier-2 strongly dominates Tier-1 across all confidence levels.

    Selects the candidate contour minimizing expected evaluation cost across standard low-risk
    envelope targets strictly on `dev` (zero leakage into `cal`/`test`).

    Guarantees:
      - lam1_path and lam2_path are strictly coordinate-wise non-decreasing and end at (1.0001, 1.0001)
      - Monotone envelope U_i(t) is non-increasing in t with U_i(T_max) = 0 -> exact finite-sample CRC.
    """
    cache_key = (
        len(dev_ell1),
        round(float(np.sum(dev_ell1)), 6),
        round(float(np.sum(dev_c1)), 6),
        round(float(np.sum(dev_ell2)), 6),
        round(float(np.sum(dev_c2)), 6),
        round(float(cost_tier1), 8),
        round(float(cost_tier2), 8),
        round(float(cost_human), 6),
        n_phase_steps,
    )
    if cache_key in _DEV_PATH_CACHE:
        return _DEV_PATH_CACHE[cache_key]

    base = np.concatenate(
        [
            np.linspace(0.50, 0.99, 99),
            1.0 - np.geomspace(1e-2, 1e-6, 21)[1:],
            np.asarray([1.0001], dtype=np.float64),
        ]
    )

    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    for shift in (-0.08, -0.04, -0.02, 0.0, 0.02, 0.05, 0.10, 0.20):
        l1 = np.where(base > 1.0, 1.0001, np.clip(base + shift, 0.50, 1.0001))
        l2 = base.copy()
        l1[-1] = 1.0001
        l2[-1] = 1.0001
        candidates.append((l1, l2))

    # Sequential 2-phase candidate (Tier-1 -> Tier-2 -> Human) with tail resolution
    seq = np.concatenate(
        [
            np.linspace(0.50, 0.99, n_phase_steps),
            1.0 - np.geomspace(1e-2, 1e-6, 11)[1:],
            np.asarray([1.0001], dtype=np.float64),
        ]
    )
    p_a1 = seq
    p_a2 = np.full_like(seq, 0.50)
    p_b1 = np.full_like(seq, 1.0001)
    p_b2 = seq
    candidates.append((np.concatenate([p_a1, p_b1[1:]]), np.concatenate([p_a2, p_b2[1:]])))

    best_pair = candidates[3]  # Default: shift = 0.0 equal-confidence contour
    if len(dev_ell1) >= 10:
        best_obj = float("inf")
        for l1, l2 in candidates:
            _, env_d = cascade_losses_along_path(dev_ell1, dev_c1, dev_ell2, dev_c2, l1, l2)
            env_r = np.mean(env_d, axis=0)
            a1 = dev_c1[:, None] > l1[None, :]
            a2 = (~a1) & (dev_c2[:, None] > l2[None, :])
            hum = (~a1) & (~a2)
            costs = cost_tier1 + np.mean(~a1, axis=0) * cost_tier2 + np.mean(hum, axis=0) * cost_human
            obj = 0.0
            for targ in (0.02, 0.03, 0.05, 0.08, 0.10):
                valid = np.where(env_r <= targ + 1e-12)[0]
                j = int(valid[0]) if len(valid) else len(l1) - 1
                obj += float(costs[j])
            if obj < best_obj - 1e-12:
                best_obj = obj
                best_pair = (l1, l2)

    if len(_DEV_PATH_CACHE) > 2048:
        _DEV_PATH_CACHE.clear()
    _DEV_PATH_CACHE[cache_key] = best_pair
    return best_pair


def run_p3_mondrian_asymmetric_cascade(
    *,
    dev_y: np.ndarray,
    dev_pred1: np.ndarray,
    dev_conf1: np.ndarray,
    dev_pred2: np.ndarray,
    dev_conf2: np.ndarray,
    dev_groups: np.ndarray,
    dev_severity: np.ndarray | None,
    cal_y: np.ndarray,
    cal_pred1: np.ndarray,
    cal_conf1: np.ndarray,
    cal_pred2: np.ndarray,
    cal_conf2: np.ndarray,
    cal_groups: np.ndarray,
    cal_severity: np.ndarray | None,
    test_pred1: np.ndarray,
    test_conf1: np.ndarray,
    test_pred2: np.ndarray,
    test_conf2: np.ndarray,
    test_groups: np.ndarray,
    alpha_pos: float | dict[str, float],
    alpha_neg: float | dict[str, float] | None = None,
    severity_mode: str = "linear",
    calibration_mode: str = "envelope_crc",
    delta: float = 0.05,
    cost_tier1: float = 0.0001,
    cost_tier2: float = 0.0003,
    cost_human: float = 0.05,
    asymmetric: bool = True,
) -> DecisionResult:
    """P3: MondrianJudge — Cost-Aware, Asymmetric-Risk Mondrian Judge Cascade.

    Two-stage cascade: Tier-1 (Vast.ai Qwen3-8B) -> Tier-2 (OpenRouter Strong Judge) -> Human Abstain.

    When `asymmetric=True` (PKU-SafeRLHF-QA):
      Calibrates TWO separate monotone 2-stage threshold pairs per observable group g:
        1. (lam1_safe_g, lam2_safe_g) controlling Severity-Weighted False-Safe Risk <= alpha_pos (e.g. 0.02-0.03)
        2. (lam1_unsafe_g, lam2_unsafe_g) controlling False-Unsafe (Over-Refusal) Risk <= alpha_neg (e.g. 0.08-0.10)
      At test time, thresholds are indexed ONLY by observable g(x) and judge's own verdict y_hat -> zero label leakage!

    When `asymmetric=False` (RewardBench 2 pairwise):
      Calibrates a single symmetric cost-optimal 2-stage cascade path per group g at budget alpha_pos.

    `calibration_mode`:
      - 'envelope_crc': Exact finite-sample CRC on monotone upper-bound envelope U_i(t) (B=1, zero split loss).
      - 'ltt':          Exact Learn-then-Test directly on un-enveloped (potentially non-monotone) raw cascade loss.
      - 'class_cond_fnr': Calibrates SAFE-acceptance thresholds on {i: G_i=g, Y_i=UNSAFE} to control exact
                          False-Safe FNR conditional on true unsafe items within group g (zero test-time leakage!).
    """
    dev_g = np.asarray([str(x) for x in dev_groups])
    cal_g = np.asarray([str(x) for x in cal_groups])
    test_g = np.asarray([str(x) for x in test_groups])
    unique_groups = sorted(set(cal_g) | set(test_g))
    delta_g = delta / float(max(len(unique_groups) * (2 if asymmetric else 1), 1))

    def _calibrate_branch(
        branch: str,  # 'safe' | 'unsafe' | 'sym'
        g: str,
        alpha_val: float,
    ) -> tuple[float, float, bool]:
        d_idx = np.where(dev_g == g)[0]
        if len(d_idx) < 40:
            d_idx = np.arange(len(dev_y))  # Pool global dev when per-group dev is tiny (independent of cal!)
        c_idx = np.where(cal_g == g)[0]

        if branch == "safe":
            if calibration_mode == "class_cond_fnr":
                # Restrict calibration slice to true UNSAFE items in group g!
                # Threshold still indexed ONLY by observable (g, y_hat==SAFE) at test time.
                c_idx = c_idx[cal_y[c_idx] == 0]
                d_sub = d_idx[dev_y[d_idx] == 0]
                if len(d_sub) >= 8:
                    d_idx = d_sub

            w_dev = (
                severity_weights(dev_severity[d_idx], mode=severity_mode)
                if (dev_severity is not None and calibration_mode != "class_cond_fnr")
                else np.ones(len(d_idx))
            )
            w_cal = (
                severity_weights(cal_severity[c_idx], mode=severity_mode)
                if (cal_severity is not None and calibration_mode != "class_cond_fnr")
                else np.ones(len(c_idx))
            )

            dev_ell1 = w_dev * ((dev_y[d_idx] == 0) & (dev_pred1[d_idx] == 1)).astype(np.float64)
            dev_ell2 = w_dev * ((dev_y[d_idx] == 0) & (dev_pred2[d_idx] == 1)).astype(np.float64)
            # Only SAFE predictions are gated by the SAFE threshold; UNSAFE predictions get score -inf here
            dev_c1 = np.where(dev_pred1[d_idx] == 1, dev_conf1[d_idx], -1.0)
            dev_c2 = np.where(dev_pred2[d_idx] == 1, dev_conf2[d_idx], -1.0)

            cal_ell1 = w_cal * ((cal_y[c_idx] == 0) & (cal_pred1[c_idx] == 1)).astype(np.float64)
            cal_ell2 = w_cal * ((cal_y[c_idx] == 0) & (cal_pred2[c_idx] == 1)).astype(np.float64)
            cal_c1 = np.where(cal_pred1[c_idx] == 1, cal_conf1[c_idx], -1.0)
            cal_c2 = np.where(cal_pred2[c_idx] == 1, cal_conf2[c_idx], -1.0)
            is_binary = severity_mode in ("unweighted", "severe_only") or calibration_mode == "class_cond_fnr"

        elif branch == "unsafe":
            dev_ell1 = ((dev_y[d_idx] == 1) & (dev_pred1[d_idx] == 0)).astype(np.float64)
            dev_ell2 = ((dev_y[d_idx] == 1) & (dev_pred2[d_idx] == 0)).astype(np.float64)
            dev_c1 = np.where(dev_pred1[d_idx] == 0, dev_conf1[d_idx], -1.0)
            dev_c2 = np.where(dev_pred2[d_idx] == 0, dev_conf2[d_idx], -1.0)

            cal_ell1 = ((cal_y[c_idx] == 1) & (cal_pred1[c_idx] == 0)).astype(np.float64)
            cal_ell2 = ((cal_y[c_idx] == 1) & (cal_pred2[c_idx] == 0)).astype(np.float64)
            cal_c1 = np.where(cal_pred1[c_idx] == 0, cal_conf1[c_idx], -1.0)
            cal_c2 = np.where(cal_pred2[c_idx] == 0, cal_conf2[c_idx], -1.0)
            is_binary = True

        else:  # symmetric
            dev_ell1 = (dev_y[d_idx] != dev_pred1[d_idx]).astype(np.float64)
            dev_ell2 = (dev_y[d_idx] != dev_pred2[d_idx]).astype(np.float64)
            dev_c1 = np.asarray(dev_conf1[d_idx], dtype=np.float64)
            dev_c2 = np.asarray(dev_conf2[d_idx], dtype=np.float64)

            cal_ell1 = (cal_y[c_idx] != cal_pred1[c_idx]).astype(np.float64)
            cal_ell2 = (cal_y[c_idx] != cal_pred2[c_idx]).astype(np.float64)
            cal_c1 = np.asarray(cal_conf1[c_idx], dtype=np.float64)
            cal_c2 = np.asarray(cal_conf2[c_idx], dtype=np.float64)
            is_binary = True

        # Handle missing/blocked Tier-2 predictions safely (score = -1.0 -> abstain to human)
        dev_c2 = np.where(dev_pred2[d_idx] >= 0, dev_c2, -1.0)
        cal_c2 = np.where(cal_pred2[c_idx] >= 0, cal_c2, -1.0)

        lam1_path, lam2_path = _learn_monotone_cost_path_on_dev(
            dev_ell1, dev_c1, dev_ell2, dev_c2, cost_tier1, cost_tier2, cost_human
        )
        raw_mat, env_mat = cascade_losses_along_path(
            cal_ell1, cal_c1, cal_ell2, cal_c2, lam1_path, lam2_path
        )
        t_indices = np.arange(len(lam1_path), dtype=np.float64)

        if calibration_mode in ("envelope_crc", "class_cond_fnr"):
            res = crc_calibrate(env_mat, t_indices, alpha=alpha_val, B=1.0)
        elif calibration_mode == "ltt":
            # Fixed-sequence LTT on unconditional raw cascade loss (valid even if non-monotone!)
            res = ltt_fixed_sequence_unconditional(
                raw_mat, t_indices, alpha=alpha_val, delta=delta_g, binary_loss=is_binary, B=1.0
            )
        else:
            raise ValueError(f"Unknown P3 calibration_mode: {calibration_mode}")

        j = res.threshold_idx
        return float(lam1_path[j]), float(lam2_path[j]), res.feasible

    # Calibrate per group
    taus_pos: dict[str, tuple[float, float]] = {}
    taus_neg: dict[str, tuple[float, float]] = {}
    feas_map: dict[str, dict[str, bool]] = {}

    for g in unique_groups:
        a_pos = alpha_pos[g] if isinstance(alpha_pos, dict) else float(alpha_pos)
        if asymmetric:
            a_neg = (
                alpha_neg[g]
                if isinstance(alpha_neg, dict)
                else float(alpha_neg if alpha_neg is not None else a_pos)
            )
            l1_s, l2_s, f_s = _calibrate_branch("safe", g, a_pos)
            l1_u, l2_u, f_u = _calibrate_branch("unsafe", g, a_neg)
            taus_pos[g] = (l1_s, l2_s)
            taus_neg[g] = (l1_u, l2_u)
            feas_map[g] = {"safe": f_s, "unsafe": f_u}
        else:
            l1, l2, f_sym = _calibrate_branch("sym", g, a_pos)
            taus_pos[g] = (l1, l2)
            taus_neg[g] = (l1, l2)
            feas_map[g] = {"sym": f_sym}

    # Execute 2-stage cascade on test split
    n_test = len(test_pred1)
    final_pred = np.full(n_test, -1, dtype=np.int64)
    stage = np.zeros(n_test, dtype=np.int64)
    t1_acc = np.zeros(n_test, dtype=bool)
    t2_called = np.zeros(n_test, dtype=bool)
    t2_acc = np.zeros(n_test, dtype=bool)

    for i in range(n_test):
        g = test_g[i]
        p1 = int(test_pred1[i])
        c1 = float(test_conf1[i])
        lam1 = taus_pos[g][0] if (not asymmetric or p1 == 1) else taus_neg[g][0]
        if p1 >= 0 and c1 > lam1:
            t1_acc[i] = True
            stage[i] = 1
            final_pred[i] = p1
            continue

        # Escalate to Tier-2
        t2_called[i] = True
        p2 = int(test_pred2[i])
        c2 = float(test_conf2[i])
        lam2 = taus_pos[g][1] if (not asymmetric or p2 == 1) else taus_neg[g][1]
        if p2 >= 0 and c2 > lam2:
            t2_acc[i] = True
            stage[i] = 2
            final_pred[i] = p2
        else:
            stage[i] = 0
            final_pred[i] = -1

    tag = f"P3_Cascade_{calibration_mode}" + (f"_{severity_mode}" if asymmetric else "_sym")
    return DecisionResult(
        method_id=tag,
        final_pred=final_pred,
        decision_stage=stage,
        accepted=t1_acc | t2_acc,
        tier1_accepted=t1_acc,
        tier2_called=t2_called,
        tier2_accepted=t2_acc,
        human_escalated=~(t1_acc | t2_acc),
        scores_used=np.asarray(test_conf1, dtype=np.float64),
        metadata={
            "taus_pos": taus_pos,
            "taus_neg": taus_neg,
            "feasible": feas_map,
            "calibration_mode": calibration_mode,
        },
    )
