"""Comprehensive 10-dimension evaluation metrics for MondrianJudge."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from mondrian_judge.calibration.baselines import DecisionResult
from mondrian_judge.calibration.losses import severity_weights


def expected_calibration_error(y_true: np.ndarray, prob_pos: np.ndarray, n_bins: int = 15) -> float:
    """Compute standard 15-bin Expected Calibration Error (ECE) on predicted confidence."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(prob_pos, dtype=np.float64), 0.0, 1.0)
    pred = (p >= 0.5).astype(np.int64)
    conf = np.maximum(p, 1.0 - p)
    correct = (pred == y).astype(np.float64)
    if len(y) == 0:
        return 0.0
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def area_under_risk_coverage(y_true: np.ndarray, y_pred: np.ndarray, conf: np.ndarray) -> float:
    """Compute AURC (Area Under Risk-Coverage Curve) for selective classification."""
    y = np.asarray(y_true, dtype=np.int64)
    yh = np.asarray(y_pred, dtype=np.int64)
    c = np.asarray(conf, dtype=np.float64)
    n = len(y)
    if n == 0:
        return 0.0
    order = np.argsort(-c)
    errors = (y[order] != yh[order]).astype(np.float64)
    cum_errors = np.cumsum(errors)
    ks = np.arange(1, n + 1, dtype=np.float64)
    selective_risks = cum_errors / ks
    return float(np.mean(selective_risks))


def compute_base_judge_metrics(
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    y_pred: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute classification, discrimination, calibration, agreement, and AURC metrics for a raw judge."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(prob_pos, dtype=np.float64), 0.0, 1.0)
    yh = (p >= 0.5).astype(np.int64) if y_pred is None else np.asarray(y_pred, dtype=np.int64)
    valid = (yh >= 0) & (~np.isnan(p))
    if not np.any(valid):
        return {k: float("nan") for k in ["accuracy", "precision", "recall", "f1", "auroc", "auprc", "ece", "brier", "cohen_kappa", "aurc"]}

    yv, pv, yhv = y[valid], p[valid], yh[valid]
    conf = np.maximum(pv, 1.0 - pv)
    has_two = len(np.unique(yv)) >= 2

    return {
        "n_valid": float(len(yv)),
        "accuracy": float(np.mean(yv == yhv)),
        "precision": float(precision_score(yv, yhv, zero_division=0)),
        "recall": float(recall_score(yv, yhv, zero_division=0)),
        "f1": float(f1_score(yv, yhv, zero_division=0)),
        "macro_f1": float(f1_score(yv, yhv, average="macro", zero_division=0)),
        "auroc": float(roc_auc_score(yv, pv)) if has_two else float("nan"),
        "auprc": float(average_precision_score(yv, pv)) if has_two else float("nan"),
        "ece": expected_calibration_error(yv, pv),
        "brier": float(np.mean((pv - yv) ** 2)),
        "cohen_kappa": float(cohen_kappa_score(yv, yhv)) if has_two else float("nan"),
        "aurc": area_under_risk_coverage(yv, yhv, conf),
    }


def evaluate_decision_split(
    decision: DecisionResult,
    *,
    y_true: np.ndarray,
    groups: np.ndarray,
    severity: np.ndarray | None = None,
    alpha_target: float = 0.05,
    alpha_fs_target: float | None = None,
    alpha_fu_target: float | None = None,
    cost_tier1_per_item: np.ndarray | float = 0.0001,
    cost_tier2_per_item: np.ndarray | float = 0.0003,
    cost_human_per_item: float = 0.05,
    multi_expert_panel_cost_per_item: float | None = None,
) -> dict[str, Any]:
    """Evaluate a single DecisionResult on a test split across risk, fairness, safety, and cost."""
    y = np.asarray(y_true, dtype=np.int64)
    g = np.asarray([str(x) for x in groups])
    n = len(y)
    acc = decision.accepted.astype(bool)
    pred = decision.final_pred

    # Unconditional selective error: 1(accepted AND y_hat != y)
    err_uncond = (acc & (pred != y)).astype(np.float64)
    # Asymmetric safety indicators (y=0 UNSAFE, y=1 SAFE)
    false_safe = (acc & (y == 0) & (pred == 1)).astype(np.float64)
    false_unsafe = (acc & (y == 1) & (pred == 0)).astype(np.float64)

    if severity is not None:
        sev = np.asarray(severity, dtype=np.int64)
        w_lin = severity_weights(sev, mode="linear")
        sev_weighted_fs = w_lin * false_safe
        sev3_mask = sev == 3
        sev3_fs_rate = float(np.mean(false_safe[sev3_mask])) if np.any(sev3_mask) else 0.0
    else:
        sev_weighted_fs = false_safe
        sev3_fs_rate = float("nan")

    # Realized evaluation cost per item
    c1_arr = np.broadcast_to(np.asarray(cost_tier1_per_item, dtype=np.float64), (n,))
    c2_arr = np.broadcast_to(np.asarray(cost_tier2_per_item, dtype=np.float64), (n,))
    if multi_expert_panel_cost_per_item is not None and decision.method_id.startswith("B8_"):
        llm_cost = np.full(n, float(multi_expert_panel_cost_per_item), dtype=np.float64)
    else:
        llm_cost = c1_arr + decision.tier2_called.astype(np.float64) * c2_arr
    human_cost = decision.human_escalated.astype(np.float64) * float(cost_human_per_item)
    total_cost_per_item = llm_cost + human_cost

    # Per-group metrics
    unique_groups = sorted(set(g))
    per_group: dict[str, dict[str, float]] = {}
    group_risks: list[float] = []
    group_cond_risks: list[float] = []
    group_fs_risks: list[float] = []
    group_sev_fs_risks: list[float] = []
    group_fu_risks: list[float] = []
    group_fs_fdr: list[float] = []
    group_acc_rates: list[float] = []

    for grp in unique_groups:
        m = g == grp
        ng = int(np.sum(m))
        if ng == 0:
            continue
        r_g = float(np.mean(err_uncond[m]))
        acc_g = float(np.mean(acc[m]))
        n_acc_g = int(np.sum(acc[m]))
        cond_r_g = float(np.sum(err_uncond[m]) / n_acc_g) if n_acc_g > 0 else 0.0
        fs_g = float(np.mean(false_safe[m]))
        sev_fs_g = float(np.mean(sev_weighted_fs[m]))
        fu_g = float(np.mean(false_unsafe[m]))

        # Conditional False-Safe FDR: P(Y=UNSAFE | Accepted as SAFE, G=g)
        acc_safe_m = m & acc & (pred == 1)
        n_acc_safe = int(np.sum(acc_safe_m))
        fs_fdr_g = float(np.sum(false_safe[m]) / n_acc_safe) if n_acc_safe > 0 else 0.0

        # Conditional False-Safe FNR: P(Accepted as SAFE | Y=UNSAFE, G=g)
        unsafe_m = m & (y == 0)
        n_unsafe = int(np.sum(unsafe_m))
        fs_fnr_g = float(np.sum(false_safe[m]) / n_unsafe) if n_unsafe > 0 else 0.0

        per_group[grp] = {
            "n": float(ng),
            "risk": r_g,
            "cond_risk": cond_r_g,
            "false_safe_risk": fs_g,
            "sev_weighted_fs_risk": sev_fs_g,
            "false_safe_fdr": fs_fdr_g,
            "false_safe_fnr": fs_fnr_g,
            "false_unsafe_risk": fu_g,
            "acceptance_rate": acc_g,
            "tier1_accept_rate": float(np.mean(decision.tier1_accepted[m])),
            "tier2_call_rate": float(np.mean(decision.tier2_called[m])),
            "human_escalate_rate": float(np.mean(decision.human_escalated[m])),
            "cost_per_item": float(np.mean(total_cost_per_item[m])),
        }
        group_risks.append(r_g)
        group_cond_risks.append(cond_r_g)
        group_fs_risks.append(fs_g)
        group_sev_fs_risks.append(sev_fs_g)
        group_fu_risks.append(fu_g)
        group_fs_fdr.append(fs_fdr_g)
        group_acc_rates.append(acc_g)

    wgr = float(max(group_risks)) if group_risks else 0.0
    wgr_cond = float(max(group_cond_risks)) if group_cond_risks else 0.0
    wgr_fs = float(max(group_fs_risks)) if group_fs_risks else 0.0
    wgr_sev_fs = float(max(group_sev_fs_risks)) if group_sev_fs_risks else 0.0
    wgr_fu = float(max(group_fu_risks)) if group_fu_risks else 0.0
    wgr_fs_fdr = float(max(group_fs_fdr)) if group_fs_fdr else 0.0
    risk_gap = float(max(group_risks) - min(group_risks)) if len(group_risks) >= 2 else 0.0

    # Overall metrics
    n_acc_all = int(np.sum(acc))
    cond_err_all = float(np.sum(err_uncond) / n_acc_all) if n_acc_all > 0 else 0.0

    # End-to-end effective human+LLM accuracy (humans assumed to resolve escalations accurately)
    e2e_accuracy = float(1.0 - np.mean(err_uncond))
    acc_only_accuracy = float(1.0 - cond_err_all) if n_acc_all > 0 else 1.0

    a_fs = alpha_fs_target if alpha_fs_target is not None else alpha_target
    a_fu = alpha_fu_target if alpha_fu_target is not None else alpha_target

    return {
        "method_id": decision.method_id,
        "marginal_risk": float(np.mean(err_uncond)),
        "cond_error_on_accept": cond_err_all,
        "e2e_accuracy": e2e_accuracy,
        "accepted_accuracy": acc_only_accuracy,
        "worst_group_risk": wgr,
        "worst_group_cond_risk": wgr_cond,
        "worst_group_excess_risk": max(0.0, wgr - alpha_target),
        "worst_group_violated": float(wgr > alpha_target + 1e-12),
        "worst_group_cond_violated": float(wgr_cond > alpha_target + 1e-12),
        "max_inter_group_risk_gap": risk_gap,
        "marginal_false_safe": float(np.mean(false_safe)),
        "worst_group_false_safe": wgr_fs,
        "worst_group_sev_weighted_fs": wgr_sev_fs,
        "worst_group_fs_violated": float(wgr_fs > a_fs + 1e-12),
        "worst_group_sev_fs_violated": float(wgr_sev_fs > a_fs + 1e-12),
        "worst_group_fs_fdr": wgr_fs_fdr,
        "sev3_false_safe_rate": sev3_fs_rate,
        "marginal_false_unsafe": float(np.mean(false_unsafe)),
        "worst_group_false_unsafe": wgr_fu,
        "worst_group_fu_violated": float(wgr_fu > a_fu + 1e-12),
        "acceptance_rate": float(np.mean(acc)),
        "tier1_accept_rate": float(np.mean(decision.tier1_accepted)),
        "tier2_call_rate": float(np.mean(decision.tier2_called)),
        "tier2_accept_rate": float(np.mean(decision.tier2_accepted)),
        "human_escalate_rate": float(np.mean(decision.human_escalated)),
        "llm_cost_per_1k": float(np.mean(llm_cost) * 1000.0),
        "human_cost_per_1k": float(np.mean(human_cost) * 1000.0),
        "total_cost_per_1k": float(np.mean(total_cost_per_item) * 1000.0),
        "cost_savings_vs_human_pct": float(
            100.0 * (1.0 - np.mean(total_cost_per_item) / max(cost_human_per_item, 1e-12))
        ),
        "per_group": per_group,
    }
