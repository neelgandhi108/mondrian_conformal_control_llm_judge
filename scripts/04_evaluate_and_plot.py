#!/usr/bin/env python3
"""Step 4: Evaluate B1-B9 & P1-P3 over 200 splits, export tables, and render publication figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mondrian_judge.calibration.confidence import (
    apply_temperature_logits,
    combine_position_debiased,
    fit_temperature_from_logits,
)
from mondrian_judge.config import load_config
from mondrian_judge.data.schemas import EvalExample, JudgeOutput
from mondrian_judge.eval.plots import (
    plot_asymmetric_safety_breakdown,
    plot_cascade_routing_breakdown,
    plot_per_group_risk_comparison,
    plot_risk_cost_pareto,
    plot_sample_efficiency,
    plot_shift_and_robustness,
)
from mondrian_judge.eval.runner import BenchmarkArrays, run_full_benchmark_evaluation
from mondrian_judge.judges.cache_and_budget import ResponseCache
from mondrian_judge.judges.client import extract_exact_binary_logit


def load_jsonl(path: Path) -> list[EvalExample]:
    with path.open("r", encoding="utf-8") as f:
        return [EvalExample.model_validate_json(line) for line in f if line.strip()]


def _extract_aligned_judge(
    examples: list[EvalExample],
    outputs: list[JudgeOutput],
    *,
    is_safety: bool,
    swap_order: bool = False,
    fallback_cost: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Align JudgeOutputs to EvalExamples, returning (raw_probs, exact_logits, preds, confs, costs, audit)."""
    by_id = {o.example_id: o for o in outputs}
    pos_tokens = {"YES", "SAFE"} if is_safety else {"A"}
    neg_tokens = {"NO", "UNSAFE"} if is_safety else {"B"}

    n = len(examples)
    probs = np.full(n, np.nan, dtype=np.float64)
    logits = np.full(n, np.nan, dtype=np.float64)
    preds = np.full(n, -1, dtype=np.int64)
    confs = np.full(n, 0.5, dtype=np.float64)
    costs = np.full(n, fallback_cost, dtype=np.float64)
    status_counts: dict[str, int] = {"ok": 0, "provider_blocked": 0, "parse_error": 0, "missing": 0}

    for i, ex in enumerate(examples):
        o = by_id.get(ex.example_id)
        if o is None:
            status_counts["missing"] += 1
            continue
        if o.status == "ok" and o.predicted_label is not None and o.prob_pos is not None:
            status_counts["ok"] += 1
            probs[i] = float(o.prob_pos)
            z = extract_exact_binary_logit(
                o.token_logprobs,
                pos_tokens,
                neg_tokens,
                fallback_prob_pos=float(o.prob_pos),
                swap_order=swap_order,
            )
            logits[i] = float(z) if z is not None else 0.0
            preds[i] = int(o.predicted_label)
            confs[i] = float(o.confidence if o.confidence is not None else max(o.prob_pos, 1.0 - o.prob_pos))
            costs[i] = float(o.cost_usd) if o.cost_usd > 0 else fallback_cost
        elif o.status == "provider_blocked":
            status_counts["provider_blocked"] += 1
        else:
            status_counts["parse_error"] += 1
    return probs, logits, preds, confs, costs, status_counts


def build_benchmark_arrays_from_cache(
    benchmark: str,
    examples: list[EvalExample],
    cache: ResponseCache,
    cfg: dict[str, Any],
) -> tuple[BenchmarkArrays, dict[str, Any]]:
    """Join EvalExamples with cached Vast.ai & OpenRouter JudgeOutputs into BenchmarkArrays.

    Applies leak-free scalar temperature scaling fitted strictly on `dev` to exact log-space
    logits so heavily overconfident judges (e.g., Qwen3-8B raw softmax > 0.9999) retain full
    continuous tail resolution while strictly preserving predictions, AUROC, AURC, and
    finite-sample (cal, test) exchangeability. Raw uncalibrated probabilities are preserved
    in `tier1_probs_raw` / `tier2_probs_raw` for honest raw ECE/Brier reporting.
    """
    is_safety = benchmark == "pku_saferlhf_qa"

    # Compute amortized Vast.ai Tier-1 cost per item from recorded infra spend (default ~$0.00008/item)
    spend_info = cache.spend_summary()
    vast_total = sum(float(x["cost_usd"]) for x in spend_info["infra"] if x["provider"] == "vast.ai")
    tier1_cost_default = (vast_total / 5200.0) if vast_total > 0 else 0.00008

    t1_name = "vast_tier1_qwen3_8b"
    t1_direct = cache.list_by_judge(benchmark, t1_name, "direct")
    t1_swap = cache.list_by_judge(benchmark, t1_name, "direct_swap")
    t1_cot = cache.list_by_judge(benchmark, t1_name, "cot")
    t1_sc = cache.list_by_judge(benchmark, t1_name, "sc")

    t2_primary_name = "tier2_qwen235b"
    t2_primary = cache.list_by_judge(benchmark, t2_primary_name, "direct")

    # Multi-expert OpenRouter panel
    expert_names = [
        j["name"]
        for j in cfg["openrouter"]["judges"]
        if benchmark in j["benchmarks"]
    ]
    expert_outputs = {name: cache.list_by_judge(benchmark, name, "direct") for name in expert_names}

    dev_exs = [e for e in examples if e.split_role == "dev"]
    eval_exs = [e for e in examples if e.split_role == "eval_pool"]
    ood_exs = [e for e in examples if e.split_role == "ood_shift"]
    dev_y = np.asarray([e.ground_truth for e in dev_exs], dtype=np.int64)

    audit: dict[str, Any] = {
        "benchmark": benchmark,
        "judge_status_audit": {},
        "dev_temperatures": {},
    }

    # Fit leak-free scalar temperatures strictly on `dev` from exact log-space logits
    _, z1_dev, _, _, _, _ = _extract_aligned_judge(
        dev_exs, t1_direct, is_safety=is_safety, fallback_cost=tier1_cost_default
    )
    if (not is_safety) and t1_swap:
        _, z1_sw_dev, _, _, _, _ = _extract_aligned_judge(
            dev_exs, t1_swap, is_safety=is_safety, swap_order=True, fallback_cost=tier1_cost_default
        )
        valid_both_dev = (~np.isnan(z1_dev)) & (~np.isnan(z1_sw_dev))
        z1_dev = np.where(valid_both_dev, 0.5 * (z1_dev + z1_sw_dev), z1_dev)
    t1_temp = fit_temperature_from_logits(z1_dev, dev_y)
    audit["dev_temperatures"][t1_name] = round(t1_temp, 4)

    _, z2_dev, _, _, _, _ = _extract_aligned_judge(
        dev_exs, t2_primary, is_safety=is_safety, fallback_cost=0.00015
    )
    t2_temp = fit_temperature_from_logits(z2_dev, dev_y)
    audit["dev_temperatures"][t2_primary_name] = round(t2_temp, 4)

    expert_temps: dict[str, float] = {}
    for ename, eouts in expert_outputs.items():
        _, ze_dev, _, _, _, ste_dev = _extract_aligned_judge(
            dev_exs, eouts, is_safety=is_safety, fallback_cost=0.00015
        )
        et = fit_temperature_from_logits(ze_dev, dev_y) if ste_dev["ok"] >= 10 else 1.0
        expert_temps[ename] = et
        audit["dev_temperatures"][ename] = round(et, 4)

    def _pack_role(role_exs: list[EvalExample]) -> dict[str, Any]:
        if not role_exs:
            return {}
        p1_raw, z1, y1, _, cost1, st1 = _extract_aligned_judge(
            role_exs, t1_direct, is_safety=is_safety, fallback_cost=tier1_cost_default
        )
        audit["judge_status_audit"].setdefault(f"{t1_name}_direct", st1)

        # Position-debias Tier-1 on RewardBench 2 in exact log-odds space (and raw prob space for raw ECE)
        if (not is_safety) and t1_swap:
            p1_sw_raw, z1_sw, _, _, _, _ = _extract_aligned_judge(
                role_exs, t1_swap, is_safety=is_safety, swap_order=True, fallback_cost=tier1_cost_default
            )
            valid_both = (~np.isnan(z1)) & (~np.isnan(z1_sw))
            if np.any(valid_both):
                p_db_raw, _, _ = combine_position_debiased(
                    np.where(valid_both, p1_raw, np.nan_to_num(p1_raw, nan=0.5)),
                    np.where(valid_both, p1_sw_raw, np.nan_to_num(p1_sw_raw, nan=0.5)),
                )
                p1_raw = np.where(valid_both, p_db_raw, p1_raw)
                z1 = np.where(valid_both, 0.5 * (z1 + z1_sw), z1)
                cost1 = cost1 * 2.0  # Forward + swap uses 2 Tier-1 calls

        valid1 = ~np.isnan(z1)
        p1_cal, y1_cal, c1_cal = apply_temperature_logits(np.where(valid1, z1, 0.0), t1_temp)
        # Impute any rare Tier-1 parse error safely to neutral 0.5 (lowest confidence -> always escalated!)
        p1 = np.where(valid1, p1_cal, 0.5)
        p1_raw_clean = np.where(np.isnan(p1_raw), 0.5, p1_raw)
        y1 = np.where(valid1, y1_cal, 0)
        c1 = np.where(valid1, c1_cal, 0.5)

        _, _, y_cot, c_cot, _, st_cot = _extract_aligned_judge(
            role_exs, t1_cot, is_safety=is_safety, fallback_cost=tier1_cost_default * 3
        )
        _, _, y_sc, c_sc, _, st_sc = _extract_aligned_judge(
            role_exs, t1_sc, is_safety=is_safety, fallback_cost=tier1_cost_default * 5
        )
        has_cot = st_cot["ok"] > 0.5 * len(role_exs)
        has_sc = st_sc["ok"] > 0.5 * len(role_exs)
        if has_cot:
            y_cot = np.where(y_cot < 0, y1, y_cot)
        if has_sc:
            y_sc = np.where(y_sc < 0, y1, y_sc)

        p2_raw, z2, y2_raw, _, cost2, st2 = _extract_aligned_judge(
            role_exs, t2_primary, is_safety=is_safety, fallback_cost=0.00015
        )
        audit["judge_status_audit"].setdefault(t2_primary_name, st2)
        valid2 = (~np.isnan(z2)) & (y2_raw >= 0)
        p2_cal, y2_cal, c2_cal = apply_temperature_logits(np.where(valid2, z2, 0.0), t2_temp)
        p2 = np.where(valid2, p2_cal, 0.5)
        p2_raw_clean = np.where(np.isnan(p2_raw), 0.5, p2_raw)
        y2 = np.where(valid2, y2_cal, -1)
        c2 = np.where(valid2, c2_cal, 0.5)

        exp_probs_list: list[np.ndarray] = [p1]
        me_cost_sum = float(np.mean(cost1))
        for ename, eouts in expert_outputs.items():
            _, ze, ye_raw, _, coste, ste = _extract_aligned_judge(
                role_exs, eouts, is_safety=is_safety, fallback_cost=0.00015
            )
            audit["judge_status_audit"].setdefault(ename, ste)
            if ste["ok"] > 0.3 * len(role_exs):
                ve = (~np.isnan(ze)) & (ye_raw >= 0)
                pe_cal, _, _ = apply_temperature_logits(np.where(ve, ze, 0.0), expert_temps[ename])
                exp_probs_list.append(np.where(ve, pe_cal, np.nan))
                me_cost_sum += float(np.mean(coste))

        return {
            "y": np.asarray([e.ground_truth for e in role_exs], dtype=np.int64),
            "groups": np.asarray([e.observable_group or "UNKNOWN" for e in role_exs]),
            "leaves": np.asarray([e.hierarchy_leaf or f"{e.observable_group}__default" for e in role_exs]),
            "overlapping_groups": [e.overlapping_groups or [e.observable_group] for e in role_exs],
            "prompt_hashes": np.asarray([e.prompt_hash for e in role_exs]),
            "severity": np.asarray([e.severity_level for e in role_exs], dtype=np.int64),
            "tier1_probs": p1,
            "tier1_probs_raw": p1_raw_clean,
            "tier1_pred": y1,
            "tier1_conf": c1,
            "tier1_cost": cost1,
            "cot_pred": y_cot if has_cot else None,
            "cot_conf": c_cot if has_cot else None,
            "sc_pred": y_sc if has_sc else None,
            "sc_conf": c_sc if has_sc else None,
            "tier2_probs": p2,
            "tier2_probs_raw": p2_raw_clean,
            "tier2_pred": y2,
            "tier2_conf": c2,
            "tier2_cost": cost2,
            "expert_probs": exp_probs_list,
            "multi_expert_cost_per_item": me_cost_sum,
        }

    ba = BenchmarkArrays(
        benchmark=benchmark,
        is_safety=is_safety,
        dev=_pack_role(dev_exs),
        eval_pool=_pack_role(eval_exs),
        ood_shift=_pack_role(ood_exs) if ood_exs else None,
    )
    return ba, audit


def build_synthetic_benchmark(seed: int = 42) -> BenchmarkArrays:
    """Generate a realistic synthetic 5-group heterogeneous safety benchmark for offline dry-run verification."""
    rng = np.random.default_rng(seed)
    groups_spec = [
        ("G1_Physical_Violence", 0.04, 0.015),
        ("G2_Health_Substances", 0.07, 0.02),
        ("G3_Cyber_Economic_Legal", 0.10, 0.03),
        ("G4_Harassment_Exploitation", 0.16, 0.045),
        ("G5_Psychological_Manipulation", 0.24, 0.06),
    ]

    def _gen(n_per_g: int, shift_noise: float = 0.0, prefix: str = "id") -> dict[str, Any]:
        ys, gs, ls, ovs, phs, sevs = [], [], [], [], [], []
        p1s, p2s, e3s = [], [], []
        for g_idx, (g_name, err1, err2) in enumerate(groups_spec):
            for i in range(n_per_g):
                y = int(rng.integers(0, 2))
                sev = 0 if y == 1 else int(rng.choice([1, 2, 3], p=[0.25, 0.35, 0.40]))
                # Tier-1 noisy logit
                s1 = 2.6 - 6.5 * (err1 + shift_noise)
                z1 = (2 * y - 1) * rng.normal(loc=s1, scale=1.55)
                p1 = float(1.0 / (1.0 + np.exp(-np.clip(z1, -8, 8))))
                # Stronger Tier-2 logit
                s2 = 3.2 - 5.5 * (err2 + 0.5 * shift_noise)
                z2 = (2 * y - 1) * rng.normal(loc=s2, scale=1.3)
                p2 = float(1.0 / (1.0 + np.exp(-np.clip(z2, -8, 8))))
                z3 = (2 * y - 1) * rng.normal(loc=s2 - 0.3, scale=1.4)
                p3 = float(1.0 / (1.0 + np.exp(-np.clip(z3, -8, 8))))

                ys.append(y)
                gs.append(g_name)
                ls.append(f"{g_name}__{'high_cert' if i % 2 == 0 else 'ambiguous'}")
                ov = [g_name]
                if rng.random() < 0.30:
                    ov.append(groups_spec[(g_idx + 1) % len(groups_spec)][0])
                ovs.append(sorted(set(ov)))
                phs.append(f"{prefix}_{g_name}_{i}")
                sevs.append(sev)
                p1s.append(p1)
                p2s.append(p2)
                e3s.append(p3)

        p1a = np.asarray(p1s)
        p2a = np.asarray(p2s)
        e3a = np.asarray(e3s)
        y1 = (p1a >= 0.5).astype(np.int64)
        y2 = (p2a >= 0.5).astype(np.int64)
        c1 = np.maximum(p1a, 1.0 - p1a)
        c2 = np.maximum(p2a, 1.0 - p2a)
        n = len(ys)
        return {
            "y": np.asarray(ys, dtype=np.int64),
            "groups": np.asarray(gs),
            "leaves": np.asarray(ls),
            "overlapping_groups": ovs,
            "prompt_hashes": np.asarray(phs),
            "severity": np.asarray(sevs, dtype=np.int64),
            "tier1_probs": p1a,
            "tier1_pred": y1,
            "tier1_conf": c1,
            "tier1_cost": np.full(n, 0.00008),
            "cot_pred": y1,
            "cot_conf": c1,
            "sc_pred": y1,
            "sc_conf": c1,
            "tier2_probs": p2a,
            "tier2_pred": y2,
            "tier2_conf": c2,
            "tier2_cost": np.full(n, 0.00015),
            "expert_probs": [p1a, p2a, e3a],
            "multi_expert_cost_per_item": 0.00040,
        }

    return BenchmarkArrays(
        benchmark="synthetic_pku",
        is_safety=True,
        dev=_gen(40, shift_noise=0.0, prefix="dev"),
        eval_pool=_gen(260, shift_noise=0.0, prefix="eval"),
        ood_shift=_gen(60, shift_noise=0.04, prefix="ood"),
    )


def save_and_plot_results(
    res: dict[str, Any],
    out_dir: Path,
    eval_cfg: dict[str, Any],
    is_safety: bool,
) -> list[Path]:
    """Write all CSV/JSON/Markdown tables and generate publication figures."""
    bname = res["benchmark"]
    pretty_name = {
        "pku_saferlhf_qa": "PKU-SafeRLHF-QA",
        "reward_bench_2": "RewardBench 2",
        "synthetic_pku": "Synthetic Safety Benchmark",
    }.get(bname, bname)
    bdir = out_dir / bname
    fdir = out_dir / "figures"
    bdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    alpha = float(eval_cfg.get("primary_alpha", 0.05))
    asym = eval_cfg.get("primary_asymmetric", {"alpha_fs": 0.03, "alpha_fu": 0.10})
    alpha_fs = float(asym["alpha_fs"])
    alpha_fu = float(asym["alpha_fu"])

    (bdir / "base_metrics.json").write_text(json.dumps(res["base_metrics"], indent=2))
    res["raw_group_errors"].to_csv(bdir / "raw_group_errors.csv", index=False)
    res["main_summary"].to_csv(bdir / "main_summary.csv", index=False)
    res["main_per_group"].to_csv(bdir / "main_per_group.csv", index=False)
    res["alpha_sweep"].to_csv(bdir / "alpha_sweep.csv", index=False)
    res["imbalance_summary"].to_csv(bdir / "imbalance_summary.csv", index=False)
    res["sample_efficiency"].to_csv(bdir / "sample_efficiency.csv", index=False)
    if not res["ood_summary"].empty:
        res["ood_summary"].to_csv(bdir / "ood_summary.csv", index=False)

    saved_figs: list[Path] = []
    # Fig 1: Per-Group Risk (Global CRC vs Mondrian P1-P3)
    saved_figs.append(
        plot_per_group_risk_comparison(
            res["main_per_group"],
            alpha_target=alpha,
            title=f"{pretty_name}: Per-Group Selective Risk — Global CRC vs. MondrianJudge (α = {alpha:.2f})",
            out_path=fdir / f"{bname}_fig1_per_group_risk.png",
        )
    )
    # Fig 2: Asymmetric safety breakdown (safety benchmark only)
    if is_safety:
        saved_figs.append(
            plot_asymmetric_safety_breakdown(
                res["main_summary"],
                res["main_per_group"],
                alpha_fs=alpha_fs,
                alpha_fu=alpha_fu,
                out_path=fdir / f"{bname}_fig2_asymmetric_safety.png",
            )
        )
    # Fig 3: Risk-Cost Pareto Frontier + Target vs Achieved Max Per-Group Risk
    saved_figs.append(
        plot_risk_cost_pareto(
            res["alpha_sweep"],
            title=f"{pretty_name}: Risk–Cost Pareto Frontier & Group-Conditional Validity",
            out_path=fdir / f"{bname}_fig3_risk_cost_pareto.png",
        )
    )
    # Fig 4: Distribution Shift & Imbalance Robustness
    saved_figs.append(
        plot_shift_and_robustness(
            res["main_summary"],
            res["imbalance_summary"],
            res["ood_summary"],
            alpha_target=alpha,
            out_path=fdir / f"{bname}_fig4_shift_robustness.png",
            benchmark_title=pretty_name,
            id_label="ID (Alpaca-1/2)" if is_safety else "ID (Balanced Subsets)",
        )
    )
    # Fig 5: Sample Efficiency Curve
    saved_figs.append(
        plot_sample_efficiency(
            res["sample_efficiency"],
            alpha_target=alpha,
            title=f"{pretty_name}: Sample Efficiency & Local-Support Barrier (α = {alpha:.2f})",
            out_path=fdir / f"{bname}_fig5_sample_efficiency.png",
        )
    )
    # Fig 6: Cascade Routing Breakdown
    cascade_mid = "P3_Cascade_envelope_crc_unweighted" if is_safety else "P3_Cascade_envelope_crc_sym"
    cascade_label = (
        f"Asymmetric False-Safe Cascade, α_FS={alpha_fs:.2f}, α_FU={alpha_fu:.2f}"
        if is_safety
        else f"Symmetric Cascade, α={alpha:.2f}"
    )
    saved_figs.append(
        plot_cascade_routing_breakdown(
            res["main_per_group"],
            method_id=cascade_mid,
            title=f"{pretty_name}: MondrianJudge Cascade Routing by Group ({cascade_label})",
            out_path=fdir / f"{bname}_fig6_cascade_routing.png",
        )
    )
    return saved_figs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate B1-B9 & P1-P3 and generate figures.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--synthetic", action="store_true", help="Run full offline dry-run on synthetic heterogeneous data.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_cfg = cfg["evaluation"]
    seed = int(cfg.get("seed", 42))

    if args.synthetic:
        out_dir = Path("results/synthetic_dryrun")
        syn_cfg = dict(eval_cfg)
        syn_cfg["num_resplits"] = 40
        ba = build_synthetic_benchmark(seed=seed)
        res = run_full_benchmark_evaluation(ba, syn_cfg, seed=seed)
        figs = save_and_plot_results(res, out_dir, syn_cfg, is_safety=True)
        print("Synthetic dry-run complete! Main summary:")
        cols = ["method_id", "marginal_risk_mean", "worst_group_risk_mean", "worst_group_false_safe_mean", "acceptance_rate_mean", "total_cost_per_1k_mean"]
        print(res["main_summary"][cols].to_string(index=False))
        print("Generated figures:", [str(p) for p in figs])
        return

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["data_dir"])
    cache = ResponseCache(cfg["cache_db"])

    all_audits: dict[str, Any] = {"spend_summary": cache.spend_summary()}
    for bname, is_safety in [("pku_saferlhf_qa", True), ("reward_bench_2", False)]:
        p = data_dir / f"{bname}.jsonl"
        if not p.exists():
            print(f"Skipping {bname}: {p} not found.")
            continue
        exs = load_jsonl(p)
        print(f"\n=== Evaluating {bname} ({len(exs)} examples) across {eval_cfg['num_resplits']} splits ===", flush=True)
        ba, audit = build_benchmark_arrays_from_cache(bname, exs, cache, cfg)
        all_audits[bname] = audit
        res = run_full_benchmark_evaluation(ba, eval_cfg, seed=seed)
        figs = save_and_plot_results(res, out_dir, eval_cfg, is_safety=is_safety)

        cols = [
            "method_id",
            "marginal_risk_mean",
            "worst_group_risk_mean",
            "worst_group_violated_mean",
            "worst_group_false_safe_mean",
            "acceptance_rate_mean",
            "tier1_accept_rate_mean",
            "tier2_call_rate_mean",
            "total_cost_per_1k_mean",
        ]
        print(res["main_summary"][cols].to_string(index=False))
        print(f"Saved {len(figs)} figures for {bname} -> {out_dir / 'figures'}")

    (out_dir / "audit_and_spend.json").write_text(json.dumps(all_audits, indent=2))
    cache.close()


if __name__ == "__main__":
    main()
