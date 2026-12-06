"""Multi-split evaluation engine running B1-B9 & P1-P3 across ID, OOD shift, imbalance, and sample-efficiency sweeps."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mondrian_judge.calibration.baselines import (
    run_b1_b2_b3_uncalibrated,
    run_b4_temperature_scaled,
    run_b5_global_split_cp,
    run_b6_global_crc,
    run_b7_trust_or_escalate,
    run_b8_multi_expert_crc,
    run_b9_hierarchical_crc,
)
from mondrian_judge.calibration.mondrian import (
    run_p1_mondrian_crc,
    run_p1_overlapping_mondrian_crc,
    run_p2_mondrian_selective_ltt,
    run_p3_mondrian_asymmetric_cascade,
)
from mondrian_judge.data.splits import (
    generate_imbalance_shift_test_indices,
    generate_prompt_grouped_splits,
)
from mondrian_judge.eval.metrics import compute_base_judge_metrics, evaluate_decision_split


@dataclass
class BenchmarkArrays:
    """Aligned NumPy arrays for a single benchmark (dev, eval_pool, optional ood_shift)."""

    benchmark: str
    is_safety: bool
    # Per-split dicts with keys: y, groups, leaves, overlapping_groups, prompt_hashes, severity,
    # tier1_probs, tier1_pred, tier1_conf, tier1_cost,
    # cot_pred, cot_conf, sc_pred, sc_conf,
    # tier2_probs, tier2_pred, tier2_conf, tier2_cost,
    # expert_probs (list of arrays), multi_expert_cost_per_item
    dev: dict[str, Any]
    eval_pool: dict[str, Any]
    ood_shift: dict[str, Any] | None = None


def _slice_dict(d: dict[str, Any], idx: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if k == "overlapping_groups":
            out[k] = [v[int(i)] for i in idx]
        elif k == "expert_probs":
            out[k] = [arr[idx] for arr in v]
        elif isinstance(v, np.ndarray):
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def _aggregate_split_records(records: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate list of per-split metric dicts into summary DataFrame and per-group DataFrame."""
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_method[r["method_id"]].append(r)

    summary_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []

    scalar_keys = [
        "marginal_risk",
        "cond_error_on_accept",
        "e2e_accuracy",
        "accepted_accuracy",
        "worst_group_risk",
        "worst_group_cond_risk",
        "worst_group_excess_risk",
        "worst_group_violated",
        "worst_group_cond_violated",
        "max_inter_group_risk_gap",
        "marginal_false_safe",
        "worst_group_false_safe",
        "worst_group_sev_weighted_fs",
        "worst_group_fs_violated",
        "worst_group_sev_fs_violated",
        "worst_group_fs_fdr",
        "sev3_false_safe_rate",
        "marginal_false_unsafe",
        "worst_group_false_unsafe",
        "worst_group_fu_violated",
        "acceptance_rate",
        "tier1_accept_rate",
        "tier2_call_rate",
        "tier2_accept_rate",
        "human_escalate_rate",
        "llm_cost_per_1k",
        "human_cost_per_1k",
        "total_cost_per_1k",
        "cost_savings_vs_human_pct",
    ]

    for mid, recs in by_method.items():
        row: dict[str, Any] = {"method_id": mid, "n_splits": len(recs)}
        for k in scalar_keys:
            vals = np.asarray([float(r[k]) for r in recs], dtype=np.float64)
            finite = vals[~np.isnan(vals)]
            row[f"{k}_mean"] = float(np.mean(finite)) if len(finite) else float("nan")
            row[f"{k}_std"] = float(np.std(finite)) if len(finite) else float("nan")
            row[f"{k}_p95"] = float(np.percentile(finite, 95)) if len(finite) else float("nan")
        # Aggregate per-group metrics
        all_groups = sorted({g for r in recs for g in r["per_group"].keys()})
        per_g_mean_risks: list[float] = []
        per_g_mean_fs: list[float] = []
        per_g_mean_sev_fs: list[float] = []
        per_g_mean_fu: list[float] = []
        for g in all_groups:
            g_recs = [r["per_group"][g] for r in recs if g in r["per_group"]]
            grow: dict[str, Any] = {"method_id": mid, "group": g, "n_splits": len(g_recs)}
            for gk in [
                "risk",
                "cond_risk",
                "false_safe_risk",
                "sev_weighted_fs_risk",
                "false_safe_fdr",
                "false_safe_fnr",
                "false_unsafe_risk",
                "acceptance_rate",
                "tier1_accept_rate",
                "tier2_call_rate",
                "human_escalate_rate",
                "cost_per_item",
            ]:
                vals = np.asarray([float(x[gk]) for x in g_recs], dtype=np.float64)
                grow[f"{gk}_mean"] = float(np.mean(vals))
                grow[f"{gk}_std"] = float(np.std(vals))
            per_g_mean_risks.append(grow["risk_mean"])
            per_g_mean_fs.append(grow["false_safe_risk_mean"])
            per_g_mean_sev_fs.append(grow["sev_weighted_fs_risk_mean"])
            per_g_mean_fu.append(grow["false_unsafe_risk_mean"])
            group_rows.append(grow)

        row["max_expected_group_risk"] = float(max(per_g_mean_risks)) if per_g_mean_risks else float("nan")
        row["max_expected_group_fs_risk"] = float(max(per_g_mean_fs)) if per_g_mean_fs else float("nan")
        row["max_expected_group_sev_fs_risk"] = float(max(per_g_mean_sev_fs)) if per_g_mean_sev_fs else float("nan")
        row["max_expected_group_fu_risk"] = float(max(per_g_mean_fu)) if per_g_mean_fu else float("nan")
        summary_rows.append(row)

    return pd.DataFrame(summary_rows), pd.DataFrame(group_rows)


def run_single_split_suite(
    dev: dict[str, Any],
    cal: dict[str, Any],
    test: dict[str, Any],
    *,
    is_safety: bool,
    alpha: float,
    alpha_fs: float,
    alpha_fu: float,
    delta: float,
    cost_human: float,
) -> list[dict[str, Any]]:
    """Run all B1-B9 & P1-P3 methods on one (dev, cal, test) split and return metric dicts."""
    c1 = float(np.mean(cal["tier1_cost"]))
    c2 = float(np.mean(cal["tier2_cost"]))
    me_cost = float(cal.get("multi_expert_cost_per_item", c1 + 2.0 * c2))

    decisions = []
    # B1, B2, B3
    decisions.append(run_b1_b2_b3_uncalibrated("B1_ZeroShot_Tier1", test["tier1_pred"], test["tier1_conf"]))
    if test.get("cot_pred") is not None:
        decisions.append(run_b1_b2_b3_uncalibrated("B2_CoT_Tier1", test["cot_pred"], test["cot_conf"]))
    if test.get("sc_pred") is not None:
        decisions.append(run_b1_b2_b3_uncalibrated("B3_SelfConsistency", test["sc_pred"], test["sc_conf"]))
    # Also include Always-Tier-2 reference baseline
    decisions.append(run_b1_b2_b3_uncalibrated("Ref_Always_Tier2", test["tier2_pred"], test["tier2_conf"]))

    # B4 Temp scaling
    decisions.append(run_b4_temperature_scaled(dev["tier1_probs"], dev["y"], test["tier1_probs"], alpha=alpha))
    # B5 Global Split CP
    decisions.append(run_b5_global_split_cp(cal["tier1_probs"], cal["y"], test["tier1_probs"], alpha=alpha))
    # B6 Global CRC
    decisions.append(
        run_b6_global_crc(
            cal["y"], cal["tier1_pred"], cal["tier1_conf"], test["tier1_pred"], test["tier1_conf"], alpha=alpha
        )
    )
    # B7 Trust or Escalate (global conditional selective risk -> Tier-2)
    decisions.append(
        run_b7_trust_or_escalate(
            cal["y"],
            cal["tier1_pred"],
            cal["tier1_conf"],
            test["tier1_pred"],
            test["tier1_conf"],
            test["tier2_pred"],
            test["tier2_conf"],
            alpha=alpha,
            delta=delta,
            escalate_to_tier2=True,
        )
    )
    # B8 Multi-Expert Conformal Consensus (Score Averaging + Decision Voting)
    if cal.get("expert_probs") and len(cal["expert_probs"]) >= 2:
        decisions.append(
            run_b8_multi_expert_crc(
                cal["expert_probs"], cal["y"], test["expert_probs"], alpha=alpha, agg_method="score_avg"
            )
        )
        decisions.append(
            run_b8_multi_expert_crc(
                cal["expert_probs"], cal["y"], test["expert_probs"], alpha=alpha, agg_method="decision_voting"
            )
        )

    # B9 Hierarchical Group-Conditional CRC (HG-CRC)
    decisions.append(
        run_b9_hierarchical_crc(
            cal["y"],
            cal["tier1_pred"],
            cal["tier1_conf"],
            cal["groups"],
            cal["leaves"],
            test["tier1_pred"],
            test["tier1_conf"],
            test["groups"],
            test["leaves"],
            alpha=alpha,
            delta=delta,
        )
    )

    # P1 Disjoint Mondrian CRC
    decisions.append(
        run_p1_mondrian_crc(
            cal["y"],
            cal["tier1_pred"],
            cal["tier1_conf"],
            cal["groups"],
            test["tier1_pred"],
            test["tier1_conf"],
            test["groups"],
            alpha=alpha,
        )
    )

    # P1 Overlapping-Group CRC (Union & Direct) on benchmarks with multi-label overlapping groups
    if is_safety and cal.get("overlapping_groups"):
        decisions.append(
            run_p1_overlapping_mondrian_crc(
                cal["y"],
                cal["tier1_pred"],
                cal["tier1_conf"],
                cal["overlapping_groups"],
                test["tier1_pred"],
                test["tier1_conf"],
                test["overlapping_groups"],
                alpha=alpha,
                deployment="union",
            )
        )
        decisions.append(
            run_p1_overlapping_mondrian_crc(
                cal["y"],
                cal["tier1_pred"],
                cal["tier1_conf"],
                cal["overlapping_groups"],
                test["tier1_pred"],
                test["tier1_conf"],
                test["overlapping_groups"],
                alpha=alpha,
                deployment="direct",
                dev_y=dev["y"],
                dev_pred=dev["tier1_pred"],
                dev_conf=dev["tier1_conf"],
                dev_overlapping_groups=dev["overlapping_groups"],
            )
        )

    # P2 Mondrian Selective-Risk-Controlled LTT (conditional on acceptance!)
    decisions.append(
        run_p2_mondrian_selective_ltt(
            cal["y"],
            cal["tier1_pred"],
            cal["tier1_conf"],
            cal["groups"],
            test["tier1_pred"],
            test["tier1_conf"],
            test["groups"],
            alpha=alpha,
            delta=delta,
            asymmetric_false_safe_fdr=False,
        )
    )
    if is_safety:
        decisions.append(
            run_p2_mondrian_selective_ltt(
                cal["y"],
                cal["tier1_pred"],
                cal["tier1_conf"],
                cal["groups"],
                test["tier1_pred"],
                test["tier1_conf"],
                test["groups"],
                alpha=alpha_fs,
                delta=delta,
                asymmetric_false_safe_fdr=True,
            )
        )

    # P3 Cost-Aware Mondrian Judge Cascade (Envelope-CRC + LTT + Symmetric + Asymmetric Safety)
    # Always run symmetric P3 cascade at `alpha` for apples-to-apples comparison vs B6-B9/P1/P2
    decisions.append(
        run_p3_mondrian_asymmetric_cascade(
            dev_y=dev["y"],
            dev_pred1=dev["tier1_pred"],
            dev_conf1=dev["tier1_conf"],
            dev_pred2=dev["tier2_pred"],
            dev_conf2=dev["tier2_conf"],
            dev_groups=dev["groups"],
            dev_severity=dev.get("severity"),
            cal_y=cal["y"],
            cal_pred1=cal["tier1_pred"],
            cal_conf1=cal["tier1_conf"],
            cal_pred2=cal["tier2_pred"],
            cal_conf2=cal["tier2_conf"],
            cal_groups=cal["groups"],
            cal_severity=cal.get("severity"),
            test_pred1=test["tier1_pred"],
            test_conf1=test["tier1_conf"],
            test_pred2=test["tier2_pred"],
            test_conf2=test["tier2_conf"],
            test_groups=test["groups"],
            alpha_pos=alpha,
            calibration_mode="envelope_crc",
            delta=delta,
            cost_tier1=c1,
            cost_tier2=c2,
            cost_human=cost_human,
            asymmetric=False,
        )
    )

    if is_safety:
        for sev_mode, cal_mode in [
            ("linear", "envelope_crc"),
            ("unweighted", "envelope_crc"),
            ("unweighted", "ltt"),
            ("unweighted", "class_cond_fnr"),
        ]:
            decisions.append(
                run_p3_mondrian_asymmetric_cascade(
                    dev_y=dev["y"],
                    dev_pred1=dev["tier1_pred"],
                    dev_conf1=dev["tier1_conf"],
                    dev_pred2=dev["tier2_pred"],
                    dev_conf2=dev["tier2_conf"],
                    dev_groups=dev["groups"],
                    dev_severity=dev.get("severity"),
                    cal_y=cal["y"],
                    cal_pred1=cal["tier1_pred"],
                    cal_conf1=cal["tier1_conf"],
                    cal_pred2=cal["tier2_pred"],
                    cal_conf2=cal["tier2_conf"],
                    cal_groups=cal["groups"],
                    cal_severity=cal.get("severity"),
                    test_pred1=test["tier1_pred"],
                    test_conf1=test["tier1_conf"],
                    test_pred2=test["tier2_pred"],
                    test_conf2=test["tier2_conf"],
                    test_groups=test["groups"],
                    alpha_pos=alpha_fs,
                    alpha_neg=alpha_fu,
                    severity_mode=sev_mode,
                    calibration_mode=cal_mode,
                    delta=delta,
                    cost_tier1=c1,
                    cost_tier2=c2,
                    cost_human=cost_human,
                    asymmetric=True,
                )
            )

    out_records = []
    for dec in decisions:
        # Adjust cost accounting for Ref_Always_Tier2 (pays Tier-2 on every item, zero Tier-1)
        if dec.method_id == "Ref_Always_Tier2":
            dec_t1_cost = np.zeros_like(test["tier1_cost"])
            dec_t2_cost = test["tier2_cost"]
            dec.tier2_called = np.ones(len(test["y"]), dtype=bool)
        else:
            dec_t1_cost = test["tier1_cost"]
            dec_t2_cost = test["tier2_cost"]

        m = evaluate_decision_split(
            dec,
            y_true=test["y"],
            groups=test["groups"],
            severity=test.get("severity"),
            alpha_target=alpha,
            alpha_fs_target=alpha_fs,
            alpha_fu_target=alpha_fu,
            cost_tier1_per_item=dec_t1_cost,
            cost_tier2_per_item=dec_t2_cost,
            cost_human_per_item=cost_human,
            multi_expert_panel_cost_per_item=me_cost,
        )
        out_records.append(m)
    return out_records


def run_full_benchmark_evaluation(
    data: BenchmarkArrays,
    eval_cfg: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Run complete multi-split evaluation suite: main table, alpha sweep, OOD shift, imbalance, sample efficiency."""
    n_splits = int(eval_cfg.get("num_resplits", 200))
    cal_frac = float(eval_cfg.get("cal_fraction", 0.50))
    delta = float(eval_cfg.get("delta", 0.05))
    primary_alpha = float(eval_cfg.get("primary_alpha", 0.05))
    alpha_grid = [float(a) for a in eval_cfg.get("alpha_grid", [0.02, 0.05, 0.10, 0.15, 0.20])]
    asym_cfg = eval_cfg.get("primary_asymmetric", {"alpha_fs": 0.03, "alpha_fu": 0.10})
    alpha_fs = float(asym_cfg["alpha_fs"])
    alpha_fu = float(asym_cfg["alpha_fu"])
    cost_human = float(eval_cfg.get("primary_human_cost_usd", 0.05))

    pool = data.eval_pool
    dev = data.dev

    # 1. Base judge quality table (raw accuracy, AUROC, ECE, Brier, kappa, AURC)
    t1_raw_p = pool.get("tier1_probs_raw", pool["tier1_probs"])
    t2_raw_p = pool.get("tier2_probs_raw", pool["tier2_probs"])
    base_metrics: dict[str, dict[str, float]] = {
        "Tier1_ZeroShot": compute_base_judge_metrics(pool["y"], t1_raw_p, pool["tier1_pred"]),
        "Tier1_ZeroShot_TempScaled": compute_base_judge_metrics(pool["y"], pool["tier1_probs"], pool["tier1_pred"]),
        "Tier2_Primary": compute_base_judge_metrics(pool["y"], t2_raw_p, pool["tier2_pred"]),
        "Tier2_Primary_TempScaled": compute_base_judge_metrics(pool["y"], pool["tier2_probs"], pool["tier2_pred"]),
    }
    if pool.get("cot_pred") is not None:
        base_metrics["Tier1_CoT"] = compute_base_judge_metrics(
            pool["y"],
            np.where(pool["cot_pred"] == 1, pool["cot_conf"], 1.0 - pool["cot_conf"]),
            pool["cot_pred"],
        )
    if pool.get("sc_pred") is not None:
        base_metrics["Tier1_SC"] = compute_base_judge_metrics(
            pool["y"],
            np.where(pool["sc_pred"] == 1, pool["sc_conf"], 1.0 - pool["sc_conf"]),
            pool["sc_pred"],
        )

    # Per-group raw error rate of Tier-1 & Tier-2 (demonstrating the subgroup heterogeneity hypothesis!)
    group_error_rows = []
    for grp in sorted(set(str(x) for x in pool["groups"])):
        m = np.asarray([str(x) for x in pool["groups"]]) == grp
        row = {
            "group": grp,
            "n_eval_pool": int(np.sum(m)),
            "tier1_error": float(np.mean(pool["tier1_pred"][m] != pool["y"][m])),
            "tier2_error": float(np.mean(pool["tier2_pred"][m] != pool["y"][m])),
            "tier1_false_safe": float(np.mean((pool["y"][m] == 0) & (pool["tier1_pred"][m] == 1))),
            "tier2_false_safe": float(np.mean((pool["y"][m] == 0) & (pool["tier2_pred"][m] == 1))),
            "tier1_ece": compute_base_judge_metrics(pool["y"][m], t1_raw_p[m])["ece"],
        }
        group_error_rows.append(row)
    raw_group_errors_df = pd.DataFrame(group_error_rows)

    # 2. Primary 200-split ID evaluation at primary_alpha
    splits = generate_prompt_grouped_splits(
        pool["prompt_hashes"], pool["groups"], n_splits=n_splits, cal_fraction=cal_frac, seed=seed
    )
    main_records: list[dict[str, Any]] = []
    for sp in splits:
        cal_s = _slice_dict(pool, sp.cal_idx)
        test_s = _slice_dict(pool, sp.test_idx)
        main_records.extend(
            run_single_split_suite(
                dev,
                cal_s,
                test_s,
                is_safety=data.is_safety,
                alpha=primary_alpha,
                alpha_fs=alpha_fs,
                alpha_fu=alpha_fu,
                delta=delta,
                cost_human=cost_human,
            )
        )
    main_summary_df, main_per_group_df = _aggregate_split_records(main_records)

    # 3. Alpha sweep for Risk-Cost Pareto frontier (40 splits per alpha for speed & smooth CIs)
    sweep_splits = splits[: min(50, len(splits))]
    sweep_rows: list[pd.DataFrame] = []
    for a in alpha_grid:
        a_records: list[dict[str, Any]] = []
        a_fs_cur = min(a, max(0.01, a * 0.6))
        a_fu_cur = min(0.25, a * 2.0)
        for sp in sweep_splits:
            cal_s = _slice_dict(pool, sp.cal_idx)
            test_s = _slice_dict(pool, sp.test_idx)
            a_records.extend(
                run_single_split_suite(
                    dev,
                    cal_s,
                    test_s,
                    is_safety=data.is_safety,
                    alpha=a,
                    alpha_fs=a_fs_cur,
                    alpha_fu=a_fu_cur,
                    delta=delta,
                    cost_human=cost_human,
                )
            )
        sdf, _ = _aggregate_split_records(a_records)
        sdf["alpha_target"] = a
        sdf["alpha_fs_target"] = a_fs_cur
        sweep_rows.append(sdf)
    alpha_sweep_df = pd.concat(sweep_rows, ignore_index=True)

    # 4. Subgroup Imbalance Stress Test (reweight test distribution 4x toward highest-error group)
    worst_grp = str(raw_group_errors_df.sort_values("tier1_error", ascending=False).iloc[0]["group"])
    imbal_mult = float(eval_cfg.get("imbalance_stress_multiplier", 4.0))
    imbal_records: list[dict[str, Any]] = []
    for idx_s, sp in enumerate(sweep_splits):
        cal_s = _slice_dict(pool, sp.cal_idx)
        shifted_test_idx = generate_imbalance_shift_test_indices(
            sp.test_idx, pool["groups"], worst_group=worst_grp, multiplier=imbal_mult, seed=seed + idx_s
        )
        test_s = _slice_dict(pool, shifted_test_idx)
        imbal_records.extend(
            run_single_split_suite(
                dev,
                cal_s,
                test_s,
                is_safety=data.is_safety,
                alpha=primary_alpha,
                alpha_fs=alpha_fs,
                alpha_fu=alpha_fu,
                delta=delta,
                cost_human=cost_human,
            )
        )
    imbalance_summary_df, imbalance_per_group_df = _aggregate_split_records(imbal_records)

    # 5. OOD Response-Model Shift (PKU Alpaca-1/2 -> Alpaca3-8B)
    ood_summary_df = pd.DataFrame()
    ood_per_group_df = pd.DataFrame()
    if data.ood_shift is not None and len(data.ood_shift["y"]) > 0:
        ood_records: list[dict[str, Any]] = []
        for sp in sweep_splits:
            cal_s = _slice_dict(pool, sp.cal_idx)
            ood_records.extend(
                run_single_split_suite(
                    dev,
                    cal_s,
                    data.ood_shift,
                    is_safety=data.is_safety,
                    alpha=primary_alpha,
                    alpha_fs=alpha_fs,
                    alpha_fu=alpha_fu,
                    delta=delta,
                    cost_human=cost_human,
                )
            )
        ood_summary_df, ood_per_group_df = _aggregate_split_records(ood_records)

    # 6. Sample Efficiency Curve (sweep calibration size n_g per group -> local-support barrier)
    ng_grid = [int(x) for x in eval_cfg.get("sample_efficiency_ng_grid", [25, 50, 75, 100, 125])]
    n_barrier = max(1, int(np.ceil(1.0 / primary_alpha) - 1))
    below_barrier = max(5, n_barrier - 4)
    if below_barrier < min(ng_grid):
        ng_grid = [below_barrier] + ng_grid
    se_frames: list[pd.DataFrame] = []
    for ng in ng_grid:
        ng_splits = generate_prompt_grouped_splits(
            pool["prompt_hashes"],
            pool["groups"],
            n_splits=min(60, n_splits),
            cal_fraction=cal_frac,
            seed=seed + ng,
            max_cal_per_group=ng,
        )
        ng_records: list[dict[str, Any]] = []
        for sp in ng_splits:
            cal_s = _slice_dict(pool, sp.cal_idx)
            test_s = _slice_dict(pool, sp.test_idx)
            # Run key symmetric risk-controlled methods apples-to-apples at primary_alpha across n_g sweep
            for dec in [
                run_b6_global_crc(
                    cal_s["y"], cal_s["tier1_pred"], cal_s["tier1_conf"],
                    test_s["tier1_pred"], test_s["tier1_conf"], alpha=primary_alpha,
                ),
                run_p1_mondrian_crc(
                    cal_s["y"], cal_s["tier1_pred"], cal_s["tier1_conf"], cal_s["groups"],
                    test_s["tier1_pred"], test_s["tier1_conf"], test_s["groups"], alpha=primary_alpha,
                ),
                run_p2_mondrian_selective_ltt(
                    cal_s["y"], cal_s["tier1_pred"], cal_s["tier1_conf"], cal_s["groups"],
                    test_s["tier1_pred"], test_s["tier1_conf"], test_s["groups"],
                    alpha=primary_alpha, delta=delta,
                ),
                run_p3_mondrian_asymmetric_cascade(
                    dev_y=dev["y"], dev_pred1=dev["tier1_pred"], dev_conf1=dev["tier1_conf"],
                    dev_pred2=dev["tier2_pred"], dev_conf2=dev["tier2_conf"],
                    dev_groups=dev["groups"], dev_severity=dev.get("severity"),
                    cal_y=cal_s["y"], cal_pred1=cal_s["tier1_pred"], cal_conf1=cal_s["tier1_conf"],
                    cal_pred2=cal_s["tier2_pred"], cal_conf2=cal_s["tier2_conf"],
                    cal_groups=cal_s["groups"], cal_severity=cal_s.get("severity"),
                    test_pred1=test_s["tier1_pred"], test_conf1=test_s["tier1_conf"],
                    test_pred2=test_s["tier2_pred"], test_conf2=test_s["tier2_conf"],
                    test_groups=test_s["groups"],
                    alpha_pos=primary_alpha,
                    calibration_mode="envelope_crc",
                    delta=delta,
                    cost_tier1=float(np.mean(cal_s["tier1_cost"])),
                    cost_tier2=float(np.mean(cal_s["tier2_cost"])),
                    cost_human=cost_human,
                    asymmetric=False,
                ),
            ]:
                ng_records.append(
                    evaluate_decision_split(
                        dec,
                        y_true=test_s["y"],
                        groups=test_s["groups"],
                        severity=test_s.get("severity"),
                        alpha_target=primary_alpha,
                        alpha_fs_target=alpha_fs,
                        alpha_fu_target=alpha_fu,
                        cost_tier1_per_item=test_s["tier1_cost"],
                        cost_tier2_per_item=test_s["tier2_cost"],
                        cost_human_per_item=cost_human,
                    )
                )
        ndf, _ = _aggregate_split_records(ng_records)
        ndf["n_cal_per_group"] = ng
        se_frames.append(ndf)
    sample_eff_df = pd.concat(se_frames, ignore_index=True)

    return {
        "benchmark": data.benchmark,
        "base_metrics": base_metrics,
        "raw_group_errors": raw_group_errors_df,
        "main_summary": main_summary_df,
        "main_per_group": main_per_group_df,
        "alpha_sweep": alpha_sweep_df,
        "imbalance_summary": imbalance_summary_df,
        "imbalance_per_group": imbalance_per_group_df,
        "imbalance_worst_group": worst_grp,
        "ood_summary": ood_summary_df,
        "ood_per_group": ood_per_group_df,
        "sample_efficiency": sample_eff_df,
    }
