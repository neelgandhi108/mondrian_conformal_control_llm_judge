"""Implementation of all 9 baseline methods (B1-B9) for LLM-as-a-Judge selective evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mondrian_judge.calibration.confidence import (
    aggregate_multi_expert,
    apply_temperature,
    fit_temperature,
)
from mondrian_judge.calibration.conformal import (
    crc_calibrate,
    default_lambda_grid,
    ltt_bonferroni_calibrate,
    split_conformal_quantile,
)
from mondrian_judge.calibration.losses import symmetric_selective_loss_matrix


@dataclass
class DecisionResult:
    """Unified test-time output for any baseline (B1-B9) or proposed method (P1-P3).

    decision_stage per example:
      1 = auto-accepted by Tier-1 (or single judge)
      2 = escalated to and auto-accepted by Tier-2
      0 = abstained / escalated to human evaluator (assumed error = 0)
    """

    method_id: str
    final_pred: np.ndarray  # (N,) int in {0, 1} (-1 if abstained to human)
    decision_stage: np.ndarray  # (N,) int in {0, 1, 2}
    accepted: np.ndarray  # (N,) bool (True iff stage in {1, 2})
    tier1_accepted: np.ndarray  # (N,) bool
    tier2_called: np.ndarray  # (N,) bool
    tier2_accepted: np.ndarray  # (N,) bool
    human_escalated: np.ndarray  # (N,) bool
    scores_used: np.ndarray  # (N,) float confidence used for ranking / AURC
    metadata: dict[str, object] = field(default_factory=dict)


def run_b1_b2_b3_uncalibrated(
    method_id: str,
    test_pred: np.ndarray,
    test_conf: np.ndarray,
) -> DecisionResult:
    """B1 (Zero-Shot), B2 (CoT), or B3 (Self-Consistency): 100% auto-accept without risk control."""
    n = len(test_pred)
    ones = np.ones(n, dtype=bool)
    zeros = np.zeros(n, dtype=bool)
    return DecisionResult(
        method_id=method_id,
        final_pred=np.asarray(test_pred, dtype=np.int64),
        decision_stage=np.ones(n, dtype=np.int64),
        accepted=ones,
        tier1_accepted=ones,
        tier2_called=zeros,
        tier2_accepted=zeros,
        human_escalated=zeros,
        scores_used=np.asarray(test_conf, dtype=np.float64),
    )


def run_b4_temperature_scaled(
    dev_probs: np.ndarray,
    dev_y: np.ndarray,
    test_probs: np.ndarray,
    alpha: float,
) -> DecisionResult:
    """B4: Temperature scaling fitted on dev + naive probability cutoff c_cal > 1 - alpha."""
    temp = fit_temperature(dev_probs, dev_y)
    _, pred, conf = apply_temperature(test_probs, temp)
    acc = conf > (1.0 - alpha)
    stage = np.where(acc, 1, 0).astype(np.int64)
    return DecisionResult(
        method_id="B4_TempScale",
        final_pred=np.where(acc, pred, -1),
        decision_stage=stage,
        accepted=acc,
        tier1_accepted=acc,
        tier2_called=np.zeros(len(pred), dtype=bool),
        tier2_accepted=np.zeros(len(pred), dtype=bool),
        human_escalated=~acc,
        scores_used=conf,
        metadata={"temperature": temp, "threshold": 1.0 - alpha},
    )


def run_b5_global_split_cp(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    test_probs: np.ndarray,
    alpha: float,
) -> DecisionResult:
    """B5: Global Split Conformal Prediction.

    Nonconformity score s(x, y) = 1 - P(Y = y | x).
    Constructs prediction set C(x) = {y in {0,1} : 1 - P(y|x) <= q_hat}.
    Auto-accepts iff |C(x)| == 1 (singleton prediction set); abstains otherwise.
    """
    p_cal = np.asarray(cal_probs, dtype=np.float64)
    y_cal = np.asarray(cal_y, dtype=np.int64)
    p_true_cal = np.where(y_cal == 1, p_cal, 1.0 - p_cal)
    q_hat = split_conformal_quantile(1.0 - p_true_cal, alpha=alpha)

    p_test = np.asarray(test_probs, dtype=np.float64)
    in_1 = (1.0 - p_test) <= q_hat + 1e-12
    in_0 = p_test <= q_hat + 1e-12
    singleton = in_1 ^ in_0
    pred = np.where(in_1, 1, 0)
    conf = np.maximum(p_test, 1.0 - p_test)

    return DecisionResult(
        method_id="B5_Global_SplitCP",
        final_pred=np.where(singleton, pred, -1),
        decision_stage=np.where(singleton, 1, 0).astype(np.int64),
        accepted=singleton,
        tier1_accepted=singleton,
        tier2_called=np.zeros(len(p_test), dtype=bool),
        tier2_accepted=np.zeros(len(p_test), dtype=bool),
        human_escalated=~singleton,
        scores_used=conf,
        metadata={"q_hat": q_hat},
    )


def run_b6_global_crc(
    cal_y: np.ndarray,
    cal_pred: np.ndarray,
    cal_conf: np.ndarray,
    test_pred: np.ndarray,
    test_conf: np.ndarray,
    alpha: float,
    lambdas: np.ndarray | None = None,
    *,
    cal_loss_matrix: np.ndarray | None = None,
) -> DecisionResult:
    """B6: Global Conformal Risk Control (Angelopoulos et al., ICLR 2024)."""
    grid = default_lambda_grid() if lambdas is None else lambdas
    lmat = (
        symmetric_selective_loss_matrix(cal_y, cal_pred, cal_conf, grid)
        if cal_loss_matrix is None
        else cal_loss_matrix
    )
    res = crc_calibrate(lmat, grid, alpha=alpha, B=1.0)
    acc = np.asarray(test_conf, dtype=np.float64) > res.threshold
    return DecisionResult(
        method_id="B6_Global_CRC",
        final_pred=np.where(acc, test_pred, -1),
        decision_stage=np.where(acc, 1, 0).astype(np.int64),
        accepted=acc,
        tier1_accepted=acc,
        tier2_called=np.zeros(len(test_pred), dtype=bool),
        tier2_accepted=np.zeros(len(test_pred), dtype=bool),
        human_escalated=~acc,
        scores_used=np.asarray(test_conf, dtype=np.float64),
        metadata={"threshold": res.threshold, "feasible": res.feasible},
    )


def run_b7_trust_or_escalate(
    cal_y: np.ndarray,
    cal_pred1: np.ndarray,
    cal_conf1: np.ndarray,
    test_pred1: np.ndarray,
    test_conf1: np.ndarray,
    test_pred2: np.ndarray,
    test_conf2: np.ndarray,
    alpha: float,
    delta: float = 0.05,
    escalate_to_tier2: bool = True,
) -> DecisionResult:
    """B7: Trust or Escalate (Jung et al., ICLR 2025).

    Calibrates global selective risk P(Y_hat_1 != Y | Accept_1) <= alpha with probability 1 - delta
    via exact Binomial UCB (Bonferroni over compact 20-threshold grid). Uncertain items escalate
    to the stronger Tier-2 judge (or human if escalate_to_tier2=False).
    """
    grid = np.concatenate(
        [np.linspace(0.50, 0.95, 13), np.asarray([0.96, 0.97, 0.98, 0.99, 0.995, 0.998, 1.0001], dtype=np.float64)]
    )
    lmat = symmetric_selective_loss_matrix(cal_y, cal_pred1, cal_conf1, grid)
    acc_mat = (np.asarray(cal_conf1, dtype=np.float64)[:, None] > grid[None, :]).astype(np.float64)
    res = ltt_bonferroni_calibrate(
        lmat, acc_mat, grid, alpha=alpha, delta=delta, conditional_on_accept=True, binary_loss=True
    )

    acc1 = np.asarray(test_conf1, dtype=np.float64) > res.threshold
    if escalate_to_tier2:
        t2_called = ~acc1
        t2_ok = t2_called & (np.asarray(test_pred2) >= 0)
        final_pred = np.where(acc1, test_pred1, np.where(t2_ok, test_pred2, -1))
        stage = np.where(acc1, 1, np.where(t2_ok, 2, 0)).astype(np.int64)
        return DecisionResult(
            method_id="B7_TrustOrEscalate",
            final_pred=final_pred,
            decision_stage=stage,
            accepted=acc1 | t2_ok,
            tier1_accepted=acc1,
            tier2_called=t2_called,
            tier2_accepted=t2_ok,
            human_escalated=~(acc1 | t2_ok),
            scores_used=np.asarray(test_conf1, dtype=np.float64),
            metadata={"threshold": res.threshold, "feasible": res.feasible},
        )

    return DecisionResult(
        method_id="B7_TrustOrEscalate_Abstain",
        final_pred=np.where(acc1, test_pred1, -1),
        decision_stage=np.where(acc1, 1, 0).astype(np.int64),
        accepted=acc1,
        tier1_accepted=acc1,
        tier2_called=np.zeros(len(test_pred1), dtype=bool),
        tier2_accepted=np.zeros(len(test_pred1), dtype=bool),
        human_escalated=~acc1,
        scores_used=np.asarray(test_conf1, dtype=np.float64),
        metadata={"threshold": res.threshold, "feasible": res.feasible},
    )


def run_b8_multi_expert_crc(
    cal_expert_probs: list[np.ndarray],
    cal_y: np.ndarray,
    test_expert_probs: list[np.ndarray],
    alpha: float,
    agg_method: str = "score_avg",
    lambdas: np.ndarray | None = None,
) -> DecisionResult:
    """B8: Multi-Expert Conformal Consensus (EMNLP 2026 style: Score Averaging / Decision Voting + Global CRC)."""
    _, cal_pred, cal_conf = aggregate_multi_expert(cal_expert_probs, method=agg_method)
    _, test_pred, test_conf = aggregate_multi_expert(test_expert_probs, method=agg_method)
    grid = default_lambda_grid() if lambdas is None else lambdas
    lmat = symmetric_selective_loss_matrix(cal_y, cal_pred, cal_conf, grid)
    res = crc_calibrate(lmat, grid, alpha=alpha, B=1.0)
    acc = test_conf > res.threshold
    return DecisionResult(
        method_id=f"B8_MultiExpert_{agg_method}",
        final_pred=np.where(acc, test_pred, -1),
        decision_stage=np.where(acc, 1, 0).astype(np.int64),
        accepted=acc,
        tier1_accepted=acc,
        tier2_called=np.ones(len(test_pred), dtype=bool),  # Multi-expert queries all panel judges!
        tier2_accepted=np.zeros(len(test_pred), dtype=bool),
        human_escalated=~acc,
        scores_used=test_conf,
        metadata={"threshold": res.threshold, "feasible": res.feasible, "agg_method": agg_method},
    )


def run_b9_hierarchical_crc(
    cal_y: np.ndarray,
    cal_pred: np.ndarray,
    cal_conf: np.ndarray,
    cal_groups: np.ndarray,
    cal_leaves: np.ndarray,
    test_pred: np.ndarray,
    test_conf: np.ndarray,
    test_groups: np.ndarray,
    test_leaves: np.ndarray,
    alpha: float,
    delta: float = 0.05,
) -> DecisionResult:
    """B9: Hierarchical Group-Conditional CRC (HG-CRC, arXiv:2607.24562, Jul 2026).

    3-level hierarchy H:
      Level 2 (Leaves):  fine observable leaf node (e.g., macro_domain__high/ambiguous)
      Level 1 (Groups):  macro domain / benchmark subset
      Level 0 (Root):    global node

    Calibrates each node v in H via Binomial UCB with Bonferroni delta_v = delta / |H|
    and bottom-up residual calibration (each ancestor is calibrated strictly on examples
    NOT already accepted by a certified descendant), then applies leaf-first routing at test time.
    """
    unique_leaves = sorted(set(str(x) for x in cal_leaves))
    unique_groups = sorted(set(str(x) for x in cal_groups))
    n_nodes = 1 + len(unique_groups) + len(unique_leaves)
    delta_node = delta / float(max(n_nodes, 1))
    grid = np.asarray(
        [0.50, 0.60, 0.70, 0.78, 0.84, 0.88, 0.91, 0.93, 0.945, 0.96, 0.975, 0.985, 0.992, 0.996, 1.0001],
        dtype=np.float64,
    )

    cal_l = np.asarray([str(x) for x in cal_leaves])
    cal_g = np.asarray([str(x) for x in cal_groups])
    cal_c = np.asarray(cal_conf, dtype=np.float64)

    def _fit_node(idx: np.ndarray) -> float | None:
        if len(idx) == 0:
            return None
        lmat = symmetric_selective_loss_matrix(cal_y[idx], cal_pred[idx], cal_c[idx], grid)
        acc_mat = (cal_c[idx, None] > grid[None, :]).astype(np.float64)
        res = ltt_bonferroni_calibrate(
            lmat, acc_mat, grid, alpha=alpha, delta=delta_node, conditional_on_accept=True, binary_loss=True
        )
        return res.threshold if res.feasible else None

    # 1. Calibrate leaves
    leaf_tau: dict[str, float | None] = {}
    cal_handled = np.zeros(len(cal_y), dtype=bool)
    for lf in unique_leaves:
        idx = np.where(cal_l == lf)[0]
        tau = _fit_node(idx)
        leaf_tau[lf] = tau
        if tau is not None:
            cal_handled[idx[cal_c[idx] > tau]] = True

    # 2. Calibrate intermediate groups on residual (not accepted by certified leaf)
    group_tau: dict[str, float | None] = {}
    for g in unique_groups:
        idx = np.where((cal_g == g) & (~cal_handled))[0]
        tau = _fit_node(idx)
        group_tau[g] = tau
        if tau is not None:
            cal_handled[idx[cal_c[idx] > tau]] = True

    # 3. Calibrate root on remaining residual
    root_idx = np.where(~cal_handled)[0]
    root_tau = _fit_node(root_idx)

    # 4. Leaf-first inference policy
    n_test = len(test_pred)
    acc = np.zeros(n_test, dtype=bool)
    for i in range(n_test):
        lf = str(test_leaves[i])
        g = str(test_groups[i])
        c = float(test_conf[i])
        tau_l = leaf_tau.get(lf)
        if tau_l is not None and c > tau_l:
            acc[i] = True
            continue
        tau_g = group_tau.get(g)
        if tau_g is not None and c > tau_g:
            acc[i] = True
            continue
        if root_tau is not None and c > root_tau:
            acc[i] = True

    return DecisionResult(
        method_id="B9_HG_CRC",
        final_pred=np.where(acc, test_pred, -1),
        decision_stage=np.where(acc, 1, 0).astype(np.int64),
        accepted=acc,
        tier1_accepted=acc,
        tier2_called=np.zeros(n_test, dtype=bool),
        tier2_accepted=np.zeros(n_test, dtype=bool),
        human_escalated=~acc,
        scores_used=np.asarray(test_conf, dtype=np.float64),
        metadata={
            "n_nodes": n_nodes,
            "leaf_tau": leaf_tau,
            "group_tau": group_tau,
            "root_tau": root_tau,
        },
    )
