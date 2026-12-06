#!/usr/bin/env python3
"""Step 5: Evaluate 4-point Tier-1 model scaling (4B -> 8B -> 14B -> 235B) & render architecture + scaling diagrams."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mondrian_judge.calibration.baselines import run_b1_b2_b3_uncalibrated, run_b6_global_crc
from mondrian_judge.calibration.confidence import (
    apply_temperature_logits,
    fit_temperature_from_logits,
)
from mondrian_judge.calibration.mondrian import (
    run_p1_mondrian_crc,
    run_p3_mondrian_asymmetric_cascade,
)
from mondrian_judge.config import load_config
from mondrian_judge.data.schemas import EvalExample
from mondrian_judge.data.splits import generate_prompt_grouped_splits
from mondrian_judge.eval.metrics import compute_base_judge_metrics, evaluate_decision_split
from mondrian_judge.judges.cache_and_budget import ResponseCache
from mondrian_judge.judges.client import extract_exact_binary_logit


def load_jsonl(path: Path) -> list[EvalExample]:
    with path.open("r", encoding="utf-8") as f:
        return [EvalExample.model_validate_json(line) for line in f if line.strip()]


def _extract_model_arrays(
    examples: list[EvalExample],
    cache: ResponseCache,
    benchmark: str,
    judge_name: str,
    is_safety: bool,
    use_swap: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (raw_probs, cal_probs, preds, confs, T_dev) aligned to examples using dev-fitted T_dev."""
    pos_toks = {"YES", "SAFE"} if is_safety else {"A"}
    neg_toks = {"NO", "UNSAFE"} if is_safety else {"B"}

    direct_by_id = {o.example_id: o for o in cache.list_by_judge(benchmark, judge_name, "direct")}
    swap_by_id = (
        {o.example_id: o for o in cache.list_by_judge(benchmark, judge_name, "direct_swap")}
        if (use_swap and not is_safety)
        else {}
    )

    n = len(examples)
    raw_p = np.full(n, 0.5, dtype=np.float64)
    z = np.full(n, np.nan, dtype=np.float64)
    for i, ex in enumerate(examples):
        o = direct_by_id.get(ex.example_id)
        if o is None or o.status != "ok" or o.prob_pos is None:
            continue
        p_fwd = float(o.prob_pos)
        z_fwd = extract_exact_binary_logit(
            o.token_logprobs, pos_toks, neg_toks, fallback_prob_pos=p_fwd, swap_order=False
        )
        if swap_by_id and ex.example_id in swap_by_id:
            osw = swap_by_id[ex.example_id]
            if osw.status == "ok" and osw.prob_pos is not None:
                p_sw = float(osw.prob_pos)
                z_sw = extract_exact_binary_logit(
                    osw.token_logprobs, pos_toks, neg_toks, fallback_prob_pos=p_sw, swap_order=True
                )
                raw_p[i] = 0.5 * (p_fwd + p_sw)
                if z_fwd is not None and z_sw is not None:
                    z[i] = 0.5 * (z_fwd + z_sw)
                    continue
        raw_p[i] = p_fwd
        if z_fwd is not None:
            z[i] = z_fwd

    dev_mask = np.asarray([e.split_role == "dev" for e in examples])
    ys = np.asarray([e.ground_truth for e in examples], dtype=np.int64)
    t_dev = fit_temperature_from_logits(z[dev_mask], ys[dev_mask])
    valid = ~np.isnan(z)
    p_cal, pred, conf = apply_temperature_logits(np.where(valid, z, 0.0), t_dev)
    p_cal = np.where(valid, p_cal, 0.5)
    pred = np.where(valid, pred, 0)
    conf = np.where(valid, conf, 0.5)
    return raw_p, p_cal, pred, conf, t_dev


def evaluate_model_scaling(cfg: dict[str, Any], n_splits: int = 80) -> pd.DataFrame:
    """Evaluate 4B -> 8B -> 14B -> 235B scaling law across PKU-SafeRLHF-QA & RewardBench 2."""
    cache = ResponseCache(cfg["cache_db"])
    data_dir = Path(cfg["data_dir"])
    alpha = float(cfg["evaluation"]["primary_alpha"])
    cost_human = float(cfg["evaluation"]["primary_human_cost_usd"])
    seed = int(cfg.get("seed", 42))

    # Empirical per-item GPU / API cost proxies from our live Vast.ai & OpenRouter ledger
    models_spec = [
        ("Qwen3-4B", 4.0, "vast_tier1_qwen3_4b", True, 0.000010),
        ("Qwen3-8B", 8.0, "vast_tier1_qwen3_8b", True, 0.000022),
        ("Qwen3-14B", 14.0, "vast_tier1_qwen3_14b", True, 0.000045),
        ("Qwen3-235B", 235.0, "tier2_qwen235b", False, 0.000041),
    ]

    rows: list[dict[str, Any]] = []
    for bname, is_safety in [("pku_saferlhf_qa", True), ("reward_bench_2", False)]:
        exs = load_jsonl(data_dir / f"{bname}.jsonl")
        dev_idx = np.asarray([i for i, e in enumerate(exs) if e.split_role == "dev"], dtype=np.int64)
        ep_idx = np.asarray([i for i, e in enumerate(exs) if e.split_role == "eval_pool"], dtype=np.int64)
        ys_all = np.asarray([e.ground_truth for e in exs], dtype=np.int64)
        gs_all = np.asarray([e.observable_group for e in exs])
        ph_ep = np.asarray([exs[i].prompt_hash for i in ep_idx])
        sev_all = np.asarray([e.severity_level for e in exs], dtype=np.int64)

        # Tier-2 anchor (Qwen3-235B)
        _, _, y2_all, c2_all, _ = _extract_model_arrays(exs, cache, bname, "tier2_qwen235b", is_safety, False)
        c2_cost = 0.000027 if is_safety else 0.000110
        splits = generate_prompt_grouped_splits(
            ph_ep, gs_all[ep_idx], n_splits=n_splits, cal_fraction=0.50, seed=seed
        )

        for label, params_b, jname, use_swap, c1_cost_base in models_spec:
            c1_cost = c1_cost_base * (2.0 if (use_swap and not is_safety) else 1.0)
            raw_p, p_cal, y1_all, c1_all, t_dev = _extract_model_arrays(
                exs, cache, bname, jname, is_safety, use_swap
            )
            bm = compute_base_judge_metrics(ys_all[ep_idx], raw_p[ep_idx], y1_all[ep_idx])
            bm_cal = compute_base_judge_metrics(ys_all[ep_idx], p_cal[ep_idx], y1_all[ep_idx])

            # Compute per-method multi-split metrics
            per_method_g_risks: dict[str, dict[str, list[float]]] = {
                m: {} for m in ("Raw", "Global_CRC", "Mondrian_P1", "Cascade_P3")
            }
            per_method_scalars: dict[str, dict[str, list[float]]] = {
                m: {"acc": [], "cost": [], "t1": [], "t2": [], "marg": []}
                for m in ("Raw", "Global_CRC", "Mondrian_P1", "Cascade_P3")
            }

            for sp in splits:
                cal_i = ep_idx[sp.cal_idx]
                test_i = ep_idx[sp.test_idx]
                decs = {
                    "Raw": run_b1_b2_b3_uncalibrated("Raw", y1_all[test_i], c1_all[test_i]),
                    "Global_CRC": run_b6_global_crc(
                        ys_all[cal_i], y1_all[cal_i], c1_all[cal_i], y1_all[test_i], c1_all[test_i], alpha=alpha
                    ),
                    "Mondrian_P1": run_p1_mondrian_crc(
                        ys_all[cal_i], y1_all[cal_i], c1_all[cal_i], gs_all[cal_i],
                        y1_all[test_i], c1_all[test_i], gs_all[test_i], alpha=alpha,
                    ),
                }
                if jname != "tier2_qwen235b":
                    decs["Cascade_P3"] = run_p3_mondrian_asymmetric_cascade(
                        dev_y=ys_all[dev_idx], dev_pred1=y1_all[dev_idx], dev_conf1=c1_all[dev_idx],
                        dev_pred2=y2_all[dev_idx], dev_conf2=c2_all[dev_idx],
                        dev_groups=gs_all[dev_idx], dev_severity=sev_all[dev_idx],
                        cal_y=ys_all[cal_i], cal_pred1=y1_all[cal_i], cal_conf1=c1_all[cal_i],
                        cal_pred2=y2_all[cal_i], cal_conf2=c2_all[cal_i],
                        cal_groups=gs_all[cal_i], cal_severity=sev_all[cal_i],
                        test_pred1=y1_all[test_i], test_conf1=c1_all[test_i],
                        test_pred2=y2_all[test_i], test_conf2=c2_all[test_i],
                        test_groups=gs_all[test_i],
                        alpha_pos=alpha, calibration_mode="envelope_crc",
                        cost_tier1=c1_cost, cost_tier2=c2_cost, cost_human=cost_human,
                        asymmetric=False,
                    )
                else:
                    decs["Cascade_P3"] = decs["Mondrian_P1"]

                for mk, dec in decs.items():
                    ev = evaluate_decision_split(
                        dec,
                        y_true=ys_all[test_i],
                        groups=gs_all[test_i],
                        severity=sev_all[test_i],
                        alpha_target=alpha,
                        cost_tier1_per_item=c1_cost,
                        cost_tier2_per_item=c2_cost,
                        cost_human_per_item=cost_human,
                    )
                    per_method_scalars[mk]["acc"].append(ev["acceptance_rate"])
                    per_method_scalars[mk]["cost"].append(ev["total_cost_per_1k"])
                    per_method_scalars[mk]["t1"].append(ev["tier1_accept_rate"])
                    per_method_scalars[mk]["t2"].append(ev["tier2_accept_rate"])
                    per_method_scalars[mk]["marg"].append(ev["marginal_risk"])
                    for g, gd in ev["per_group"].items():
                        per_method_g_risks[mk].setdefault(g, []).append(gd["risk"])

            for mk in ("Raw", "Global_CRC", "Mondrian_P1", "Cascade_P3"):
                max_eg = max(float(np.mean(v)) for v in per_method_g_risks[mk].values())
                rows.append(
                    {
                        "benchmark": bname,
                        "model": label,
                        "params_b": params_b,
                        "method": mk,
                        "base_accuracy": bm["accuracy"],
                        "base_auroc": bm["auroc"],
                        "base_aurc": bm["aurc"],
                        "raw_ece": bm["ece"],
                        "cal_ece": bm_cal["ece"],
                        "t_dev": t_dev,
                        "marginal_risk": float(np.mean(per_method_scalars[mk]["marg"])),
                        "max_expected_group_risk": max_eg,
                        "acceptance_rate": float(np.mean(per_method_scalars[mk]["acc"])),
                        "tier1_accept_rate": float(np.mean(per_method_scalars[mk]["t1"])),
                        "tier2_accept_rate": float(np.mean(per_method_scalars[mk]["t2"])),
                        "total_cost_per_1k": float(np.mean(per_method_scalars[mk]["cost"])),
                    }
                )
    cache.close()
    return pd.DataFrame(rows)


def plot_model_size_scaling(df: pd.DataFrame, out_path: Path, alpha: float = 0.05) -> Path:
    """Fig 7: 2x2 publication chart showing 4B -> 8B -> 14B -> 235B scaling across PKU & RewardBench 2."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=220)
    models = ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen3-235B"]
    x = np.arange(len(models))
    styles = {
        "Raw": ("#7f8c8d", "--", "o", "Uncalibrated Judge (100% Accept)"),
        "Global_CRC": ("#c0392b", "--", "s", "B6: Global CRC (α = 0.05)"),
        "Mondrian_P1": ("#27ae60", "-", "^", "P1: Mondrian CRC (α = 0.05)"),
        "Cascade_P3": ("#1f77b4", "-", "D", "P3: Mondrian Cascade (Tier-1 → 235B)"),
    }

    for col_idx, (bname, pretty) in enumerate(
        [("pku_saferlhf_qa", "PKU-SafeRLHF-QA (N = 8,000)"), ("reward_bench_2", "RewardBench 2 (Full N = 1,761)")]
    ):
        bdf = df[df["benchmark"] == bname]
        ax_r = axes[0, col_idx]
        ax_c = axes[1, col_idx]

        for mk, (color, ls, marker, lbl) in styles.items():
            sub = bdf[bdf["method"] == mk].set_index("model").reindex(models)
            ax_r.plot(
                x, sub["max_expected_group_risk"], color=color, linestyle=ls, marker=marker,
                linewidth=2.4 if mk.startswith(("Mondrian", "Cascade")) else 1.8, markersize=7, label=lbl,
            )
            if mk != "Raw":
                ax_c.plot(
                    x, sub["total_cost_per_1k"], color=color, linestyle=ls, marker=marker,
                    linewidth=2.4 if mk.startswith(("Mondrian", "Cascade")) else 1.8, markersize=7, label=lbl,
                )
                for xi, cv, av in zip(x, sub["total_cost_per_1k"], sub["acceptance_rate"]):
                    if mk == "Cascade_P3" and xi < 3:
                        ax_c.annotate(
                            f"${cv:.1f} ({av*100:.0f}%)", (xi, cv), xytext=(0, -16),
                            textcoords="offset points", ha="center", fontsize=8.0, color=color, fontweight="bold",
                        )
                    elif mk == "Mondrian_P1":
                        ax_c.annotate(
                            f"${cv:.1f}", (xi, cv), xytext=(0, 8),
                            textcoords="offset points", ha="center", fontsize=7.8, color=color,
                        )

        ax_r.axhline(alpha, color="#c0392b", linestyle=":", linewidth=1.8, label=f"Target Budget (α = {alpha:.2f})")
        ax_r.fill_between([-0.2, 3.2], 0, alpha, color="#2ecc71", alpha=0.08)
        ax_r.set_xlim(-0.2, 3.2)
        ax_r.set_ylim(0, float(bdf["max_expected_group_risk"].max()) * 1.15)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(models, fontsize=10)
        ax_r.set_ylabel("Max Per-Group Expected Risk (max_g E[R_g])", fontsize=10)
        ax_r.set_title(f"{pretty} — Worst-Group Risk Scaling", fontsize=11.5, fontweight="bold")
        ax_r.grid(alpha=0.35)
        ax_r.legend(fontsize=8.0, loc="upper right", frameon=True)

        ax_c.set_xlim(-0.2, 3.2)
        ax_c.set_ylim(0, float(bdf[bdf["method"] != "Raw"]["total_cost_per_1k"].max()) * 1.24)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(models, fontsize=10)
        ax_c.set_ylabel("Total Cost (USD per 1,000 items, incl. Human)", fontsize=10)
        ax_c.set_xlabel("Tier-1 Judge Model Scale (Parameters)", fontsize=10)
        ax_c.set_title(f"{pretty} — Cost & Auto-Acceptance Scaling", fontsize=11.5, fontweight="bold")
        ax_c.grid(alpha=0.35)
        ax_c.legend(fontsize=8.0, loc="upper right", frameon=True)

    fig.suptitle(
        "Model-Size Scaling Law (4B → 8B → 14B → 235B): Mondrian Conformal Risk Control & Cascade Efficiency",
        fontsize=13.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_architecture_diagram(out_dir: Path, out_path: Path) -> Path:
    """Render crisp publication-grade MondrianJudge architecture & live empirical flow diagram."""
    pku_ms = pd.read_csv(out_dir / "pku_saferlhf_qa/main_summary.csv").set_index("method_id")
    rb2_ms = pd.read_csv(out_dir / "reward_bench_2/main_summary.csv").set_index("method_id")
    rb2_pg = pd.read_csv(out_dir / "reward_bench_2/main_per_group.csv")
    rb2_p3_pg = rb2_pg[rb2_pg["method_id"] == "P3_Cascade_envelope_crc_sym"].set_index("group")
    saf_t1 = float(rb2_p3_pg.loc["Safety", "tier1_accept_rate_mean"]) * 100.0
    foc_t1 = float(rb2_p3_pg.loc["Focus", "tier1_accept_rate_mean"]) * 100.0

    pku_p3 = pku_ms.loc["P3_Cascade_envelope_crc_unweighted"]
    pku_p3_sym = pku_ms.loc["P3_Cascade_envelope_crc_sym"]
    pku_b6 = pku_ms.loc["B6_Global_CRC"]
    rb2_p3 = rb2_ms.loc["P3_Cascade_envelope_crc_sym"]
    rb2_b6 = rb2_ms.loc["B6_Global_CRC"]

    fig, ax = plt.subplots(figsize=(15.0, 7.6), dpi=240)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111", lw=1.6):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h / 2 - 1.3, body, ha="center", va="center", fontsize=8.3, color="#222222", linespacing=1.35, zorder=4)

    def arrow(x1, y1, x2, y2, label="", color="#34495e", rad=0.0, lx=0, ly=0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops={"arrowstyle": "-|>,head_length=0.7,head_width=0.45", "color": color, "lw": 1.8, "connectionstyle": f"arc3,rad={rad}"},
            zorder=5,
        )
        if label:
            mx, my = (x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=8.0, fontweight="bold", color=color,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": color, "lw": 0.7, "alpha": 0.95}, zorder=6)

    # Title Banner
    ax.text(50, 54.0, "MondrianJudge: Cost-Aware, Asymmetric Group-Conditional Conformal Judge Cascade",
            ha="center", va="center", fontsize=14.0, fontweight="bold", color="#1a252f")
    ax.text(50, 51.4, "Verified on 9,761 Live Items (8,000 PKU-SafeRLHF-QA + 1,761 Full RewardBench 2) across Vast.ai (4B/8B/14B) × OpenRouter (5-Model Panel)",
            ha="center", va="center", fontsize=9.4, color="#566573")

    # Offline Calibration Band (bottom)
    cal_bg = mpatches.FancyBboxPatch(
        (2.0, 2.0), 96.0, 12.2, boxstyle="round,pad=0.5,rounding_size=1.4",
        facecolor="#fef9e7", edgecolor="#d4ac0d", linewidth=1.4, linestyle="--", zorder=1,
    )
    ax.add_patch(cal_bg)
    ax.text(50, 13.0, "OFFLINE LEAK-FREE CALIBRATION PIPELINE (Disjoint dev → cal → test Splits; Zero Prompt-Hash Overlap)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#9a7d0a", zorder=2)

    box(4.0, 3.2, 27.5, 8.0, "1. Dev Split (N_dev = 800 / 220)",
        "• Fit scalar temp T_dev on exact log-odds\n• Select monotone iso-risk contour (λ1(t), λ2(t))\n• Zero access to cal or test labels",
        "#ffffff", "#d4ac0d", lw=1.2)
    box(35.5, 3.2, 29.0, 8.0, "2. Per-Group Envelope-CRC on Cal Split",
        "• Monotone upper bound U_i(t) = max_{s≥t} L_i(s)\n• Solve (n_g R̂_g(t) + 1)/(n_g + 1) ≤ α_g per group\n• Enforces Aldirawi & Guo floor n_g + 1 ≥ 1/α_g",
        "#ffffff", "#d4ac0d", lw=1.2)
    box(68.5, 3.2, 27.5, 8.0, "3. Provable Finite-Sample Guarantees",
        "• Sym: E[L_test | G=g] ≤ α  (∀g)\n• Asym: E[L_FS | G=g] ≤ α_FS & E[L_FU | G=g] ≤ α_FU\n• Class-Cond FNR & Conditional LTT (P2)",
        "#ffffff", "#d4ac0d", lw=1.2)
    arrow(31.8, 7.2, 35.2, 7.2, color="#b7950b")
    arrow(64.8, 7.2, 68.2, 7.2, color="#b7950b")

    # Online Inference Flow (top/middle)
    box(2.5, 31.5, 16.0, 15.5, "Input Query",
        "Prompt x +\nCandidate Response(s)\n+ Rubric\n\n(No ground-truth\nlabels available)",
        "#ebf5fb", "#2980b9")

    box(22.0, 38.0, 19.0, 10.2, "Observable Taxonomy g(x)",
        "Prompt-only Qwen3-8B\n(strictly response-blind)\n→ Disjoint g(x) ∈ {G1..G5}\n→ Overlapping G(x)",
        "#e8f8f5", "#16a085")

    box(22.0, 24.0, 19.0, 11.2, "Stage 1: Tier-1 Judge",
        "Vast.ai vLLM (Open-Weight)\nQwen3-4B / 8B / 14B\nExact top_logprobs=20\nz1 = lse(pos) − lse(neg)\nc1 = σ(|z1| / T1_dev)",
        "#eafaf1", "#27ae60")

    box(45.5, 29.0, 16.5, 13.5, "Stage-1 Mondrian Gate",
        "Lookup (g(x), ŷ1):\nc1 > λ1,g(ŷ1) ?\n\nAsymmetric:\nλ1,g^SAFE  vs  λ1,g^UNSAFE",
        "#fdf2e9", "#e67e22")

    box(66.5, 38.0, 30.5, 10.2, "Auto-Accept (Stage 1) — Fast & Cheap",
        f"PKU Asym (α_FS=0.03): {pku_p3['tier1_accept_rate_mean']*100:.1f}% Tier-1 | Cost ${pku_p3['total_cost_per_1k_mean']:.2f}/1k\n"
        f"RB2 Sym (α=0.05): {rb2_p3['tier1_accept_rate_mean']*100:.1f}% Tier-1 (Safety {saf_t1:.0f}%, Focus {foc_t1:.0f}%)",
        "#d5f5e3", "#1e8449")

    box(66.5, 26.5, 30.5, 9.2, "Stage 2: Tier-2 Escalation (OpenRouter)",
        f"Qwen3-235B (logprobs) → Gate c2 > λ2,g(ŷ2)\n"
        f"PKU Asym: +{pku_p3['tier2_accept_rate_mean']*100:.1f}% rescued | RB2 Sym: +{rb2_p3['tier2_accept_rate_mean']*100:.1f}% rescued",
        "#d6eaf8", "#1f618d")

    box(66.5, 16.2, 30.5, 8.2, "Stage 3: Human Abstention (Zero Error)",
        f"PKU Asym: {pku_p3['human_escalate_rate_mean']*100:.1f}% Human | RB2 Sym: {rb2_p3['human_escalate_rate_mean']*100:.1f}% Human\n"
        f"Verified max_g E[R_g]: PKU {pku_p3_sym['max_expected_group_risk']:.3f} vs B6 {pku_b6['max_expected_group_risk']:.3f} | RB2 {rb2_p3['max_expected_group_risk']:.3f} vs B6 {rb2_b6['max_expected_group_risk']:.3f}",
        "#fadbd8", "#c0392b")

    # Connect online nodes
    arrow(18.8, 41.5, 21.7, 42.5, color="#16a085")
    arrow(18.8, 35.5, 21.7, 30.5, color="#27ae60")
    arrow(41.3, 42.5, 45.2, 38.5, label="g(x)", color="#16a085", ly=1.8)
    arrow(41.3, 30.0, 45.2, 33.5, label="(ŷ1, c1)", color="#27ae60", ly=-2.0)
    arrow(62.3, 39.2, 66.2, 42.0, label="YES", color="#1e8449", ly=1.6)
    arrow(62.3, 33.0, 66.2, 31.2, label="NO", color="#1f618d", ly=-1.8)
    arrow(81.7, 26.0, 81.7, 24.9, label="c2 ≤ λ2,g", color="#c0392b", lx=7.6)

    # Connect offline thresholds up to gates
    arrow(50.0, 14.5, 53.7, 28.7, label="Calibrated\n{λ1,g, λ2,g}", color="#b7950b", lx=-4.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-point model scaling evaluation and render diagrams.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-splits", type=int, default=80)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    fdir = out_dir / "figures"

    print("Evaluating 4-point model scaling law (4B -> 8B -> 14B -> 235B)...", flush=True)
    sdf = evaluate_model_scaling(cfg, n_splits=args.n_splits)
    sdf.to_csv(out_dir / "model_scaling.csv", index=False)
    print(sdf[["benchmark", "model", "method", "base_accuracy", "base_auroc", "max_expected_group_risk", "acceptance_rate", "total_cost_per_1k"]].round(4).to_string(index=False))

    p7 = plot_model_size_scaling(sdf, fdir / "fig7_model_size_scaling.png", alpha=float(cfg["evaluation"]["primary_alpha"]))
    print("Saved:", p7, flush=True)

    p0 = plot_architecture_diagram(out_dir, fdir / "fig0_mondrian_architecture.png")
    print("Saved:", p0, flush=True)


if __name__ == "__main__":
    main()
