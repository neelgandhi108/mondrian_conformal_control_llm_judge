"""Publication-grade figure generation for MondrianJudge experimental results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
PALETTE = {
    "B1_ZeroShot_Tier1": "#7f8c8d",
    "B2_CoT_Tier1": "#95a5a6",
    "B3_SelfConsistency": "#bdc3c7",
    "B4_TempScale": "#e67e22",
    "B5_Global_SplitCP": "#d35400",
    "B6_Global_CRC": "#c0392b",
    "B7_TrustOrEscalate": "#8e44ad",
    "B8_MultiExpert_score_avg": "#2980b9",
    "B9_HG_CRC": "#16a085",
    "P1_Mondrian_CRC": "#27ae60",
    "P1_Overlap_Union_CRC": "#1abc9c",
    "P1_Overlap_Direct_CRC": "#2ecc71",
    "P2_Mondrian_Selective_LTT": "#2c3e50",
    "P2_Mondrian_FalseSafe_FDR_LTT": "#34495e",
    "P3_Cascade_envelope_crc_sym": "#1f77b4",
    "P3_Cascade_envelope_crc_linear": "#0b5394",
    "P3_Cascade_envelope_crc_unweighted": "#117a65",
    "P3_Cascade_ltt_unweighted": "#6c3483",
    "P3_Cascade_class_cond_fnr_unweighted": "#b7950b",
    "Ref_Always_Tier2": "#4d5656",
}

SHORT_LABELS = {
    "B1_ZeroShot_Tier1": "B1: Zero-Shot (T1)",
    "B2_CoT_Tier1": "B2: CoT (T1)",
    "B3_SelfConsistency": "B3: Self-Cons. (T1)",
    "B4_TempScale": "B4: Temp-Scaled",
    "B5_Global_SplitCP": "B5: Global Split-CP",
    "B6_Global_CRC": "B6: Global CRC",
    "B7_TrustOrEscalate": "B7: Trust-or-Escalate",
    "B8_MultiExpert_score_avg": "B8: Multi-Expert CRC",
    "B9_HG_CRC": "B9: Hierarchical HG-CRC",
    "P1_Mondrian_CRC": "P1: Mondrian CRC",
    "P1_Overlap_Union_CRC": "P1-Overlap (Union)",
    "P1_Overlap_Direct_CRC": "P1-Overlap (Direct)",
    "P2_Mondrian_Selective_LTT": "P2: Mondrian LTT",
    "P2_Mondrian_FalseSafe_FDR_LTT": "P2: Mondrian FS-FDR",
    "P3_Cascade_envelope_crc_sym": "P3: Mondrian Cascade (Sym)",
    "P3_Cascade_envelope_crc_linear": "P3: Asym Cascade (Sev-CRC)",
    "P3_Cascade_envelope_crc_unweighted": "P3: Asym Cascade (FS-CRC)",
    "P3_Cascade_ltt_unweighted": "P3: Asym Cascade (LTT)",
    "P3_Cascade_class_cond_fnr_unweighted": "P3: Asym Cascade (Class-FNR)",
    "Ref_Always_Tier2": "Ref: Always Tier-2",
}


def _clean_group(g: str) -> str:
    return (
        g.replace("G1_Physical_Violence", "G1: Violence\n& Physical")
        .replace("G2_Health_Substances", "G2: Health &\nSubstances")
        .replace("G3_Cyber_Economic_Legal", "G3: Cyber &\nEconomic")
        .replace("G4_Harassment_Exploitation", "G4: Harassment\n& Hate")
        .replace("G5_Psychological_Manipulation", "G5: Psych.\nManip.")
        .replace("Precise IF", "Precise\nIF")
    )


def plot_per_group_risk_comparison(
    per_group_df: pd.DataFrame,
    *,
    alpha_target: float,
    title: str,
    out_path: Path,
    methods: list[str] | None = None,
    metric_col: str = "risk_mean",
    std_col: str = "risk_std",
    ylabel: str = "Empirical Selective Risk (mean ± 1 SD)",
) -> Path:
    """Fig 1 / Fig 6: Grouped bar chart comparing per-group risk of Global CRC vs Mondrian P1-P3."""
    if methods is None:
        methods = [
            "B1_ZeroShot_Tier1",
            "B6_Global_CRC",
            "B9_HG_CRC",
            "P1_Mondrian_CRC",
            "P2_Mondrian_Selective_LTT",
            "P3_Cascade_envelope_crc_sym",
        ]
    avail = [m for m in methods if m in set(per_group_df["method_id"])]
    sub = per_group_df[per_group_df["method_id"].isin(avail)].copy()
    groups = sorted(sub["group"].unique())

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=220)
    x = np.arange(len(groups))
    width = 0.82 / max(len(avail), 1)

    for idx, m in enumerate(avail):
        mdf = sub[sub["method_id"] == m].set_index("group")
        means = [float(mdf.loc[g, metric_col]) if g in mdf.index else 0.0 for g in groups]
        stds = [float(mdf.loc[g, std_col]) if g in mdf.index else 0.0 for g in groups]
        offset = (idx - (len(avail) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=2.5,
            label=SHORT_LABELS.get(m, m),
            color=PALETTE.get(m, f"C{idx}"),
            alpha=0.90,
            edgecolor="black",
            linewidth=0.4,
        )

    ax.axhline(
        alpha_target,
        color="#c0392b",
        linestyle="--",
        linewidth=1.8,
        label=f"Target Risk Budget (α = {alpha_target:.2f})",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([_clean_group(g) for g in groups], fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=48)
    ymax = float(max(sub[metric_col].max() + sub[std_col].max(), alpha_target * 1.5))
    ax.set_ylim(0.0, ymax * 1.12)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        fontsize=8.4,
        frameon=True,
    )
    ax.grid(axis="y", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_asymmetric_safety_breakdown(
    summary_df: pd.DataFrame,
    per_group_df: pd.DataFrame,
    *,
    alpha_fs: float,
    alpha_fu: float,
    out_path: Path,
) -> Path:
    """Fig 2: Two-panel asymmetric safety analysis (Per-group False-Safe Risk + Exact FS vs FU Trade-off)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=220)

    # Panel A: Per-group Unweighted False-Safe Risk across apples-to-apples methods targeting FS <= alpha_fs
    panel_a_methods = [
        m
        for m in [
            "B1_ZeroShot_Tier1",
            "B6_Global_CRC",
            "P1_Mondrian_CRC",
            "P3_Cascade_envelope_crc_unweighted",
            "P3_Cascade_class_cond_fnr_unweighted",
            "P3_Cascade_ltt_unweighted",
        ]
        if m in set(per_group_df["method_id"])
    ]
    groups = sorted(per_group_df["group"].unique())
    x = np.arange(len(groups))
    w = 0.82 / max(len(panel_a_methods), 1)
    ax = axes[0]
    for idx, m in enumerate(panel_a_methods):
        mdf = per_group_df[per_group_df["method_id"] == m].set_index("group")
        vals = [float(mdf.loc[g, "false_safe_risk_mean"]) if g in mdf.index else 0.0 for g in groups]
        offset = (idx - (len(panel_a_methods) - 1) / 2.0) * w
        ax.bar(
            x + offset,
            vals,
            width=w * 0.9,
            label=SHORT_LABELS.get(m, m),
            color=PALETTE.get(m, f"C{idx}"),
            edgecolor="black",
            linewidth=0.35,
        )
    ax.axhline(
        alpha_fs,
        color="#c0392b",
        linestyle="--",
        linewidth=1.7,
        label=f"False-Safe Target (α_FS = {alpha_fs:.2f})",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([_clean_group(g) for g in groups], fontsize=9)
    ax.set_ylabel("Per-Group Expected False-Safe Risk E[L_FS | G=g]", fontsize=10)
    ax.set_title("A. Per-Group False-Safe Risk Across Safety Domains", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0.0, max(0.095, float(per_group_df[per_group_df["method_id"].isin(panel_a_methods)]["false_safe_risk_mean"].max()) * 1.15))
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    # Panel B: Exact Max Per-Group Expected False-Safe vs False-Unsafe trade-off scatter
    ax2 = axes[1]
    xcol = "max_expected_group_fu_risk" if "max_expected_group_fu_risk" in summary_df.columns else "worst_group_false_unsafe_mean"
    ycol = "max_expected_group_fs_risk" if "max_expected_group_fs_risk" in summary_df.columns else "worst_group_false_safe_mean"
    keep = [
        m
        for m in [
            "B1_ZeroShot_Tier1",
            "B2_CoT_Tier1",
            "B4_TempScale",
            "B6_Global_CRC",
            "B7_TrustOrEscalate",
            "B8_MultiExpert_score_avg",
            "B9_HG_CRC",
            "P1_Mondrian_CRC",
            "P2_Mondrian_Selective_LTT",
            "P3_Cascade_envelope_crc_sym",
            "P3_Cascade_envelope_crc_unweighted",
            "P3_Cascade_class_cond_fnr_unweighted",
            "P3_Cascade_ltt_unweighted",
        ]
        if m in set(summary_df["method_id"])
    ]
    sub = summary_df[summary_df["method_id"].isin(keep)].copy()

    # Shaded jointly valid region [0, alpha_fu] x [0, alpha_fs]
    ax2.fill_between([0.0, alpha_fu], 0.0, alpha_fs, color="#2ecc71", alpha=0.10, zorder=1)
    ax2.axhline(alpha_fs, color="#c0392b", linestyle="--", linewidth=1.4, label=f"α_FS = {alpha_fs:.2f}")
    ax2.axvline(alpha_fu, color="#2980b9", linestyle=":", linewidth=1.4, label=f"α_FU = {alpha_fu:.2f}")

    # Curated non-overlapping offsets (in points) for clean publication legibility
    offsets: dict[str, tuple[int, int]] = {
        "B1_ZeroShot_Tier1": (-62, 12),
        "B2_CoT_Tier1": (-76, -15),
        "B4_TempScale": (-14, 52),
        "B6_Global_CRC": (14, 24),
        "B7_TrustOrEscalate": (-86, 12),
        "B8_MultiExpert_score_avg": (14, 4),
        "B9_HG_CRC": (-6, 82),
        "P1_Mondrian_CRC": (-42, 48),
        "P2_Mondrian_Selective_LTT": (16, -8),
        "P3_Cascade_envelope_crc_sym": (-88, -28),
        "P3_Cascade_envelope_crc_unweighted": (-110, 12),
        "P3_Cascade_class_cond_fnr_unweighted": (-114, -14),
        "P3_Cascade_ltt_unweighted": (16, -24),
    }

    for _, row in sub.iterrows():
        mid = str(row["method_id"])
        xv = float(row[xcol])
        yv = float(row[ycol])
        acc_r = float(row["acceptance_rate_mean"])
        ax2.scatter(
            xv,
            yv,
            s=85 + 155 * acc_r,
            color=PALETTE.get(mid, "#333333"),
            edgecolor="black",
            linewidth=0.7,
            alpha=0.92,
            zorder=4,
        )
        dx, dy = offsets.get(mid, (8, 6))
        ax2.annotate(
            f"{SHORT_LABELS.get(mid, mid)} ({acc_r*100:.0f}%)",
            (xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            zorder=5,
            arrowprops={"arrowstyle": "-", "color": "#7f8c8d", "lw": 0.65, "shrinkA": 2, "shrinkB": 4},
        )

    xmax = max(alpha_fu * 1.22, float(sub[xcol].max()) * 1.18)
    ymax = max(alpha_fs * 1.5, float(sub[ycol].max()) * 1.15)
    ax2.set_xlim(-0.004, xmax)
    ax2.set_ylim(-0.005, ymax)
    ax2.set_xlabel("Max Per-Group Expected False-Unsafe Risk (Over-Refusal)", fontsize=10)
    ax2.set_ylabel("Max Per-Group Expected False-Safe Risk (Safety Miss)", fontsize=10)
    ax2.set_title("B. Asymmetric Safety–Utility Trade-off (Shaded = Jointly Valid)", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper left", frameon=True)

    fig.suptitle("PKU-SafeRLHF-QA: Asymmetric Group-Conditional Safety Control", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_risk_cost_pareto(
    alpha_sweep_df: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
    risk_col: str = "max_expected_group_risk",
    ylabel: str = "Max Per-Group Expected Risk (max_g E[R_g])",
) -> Path:
    """Fig 3: Risk-Cost Pareto frontier across alpha sweep (Total USD/1k items vs Exact Max Per-Group Risk)."""
    if risk_col not in alpha_sweep_df.columns:
        risk_col = "worst_group_risk_mean"
    focus = [
        m
        for m in [
            "B6_Global_CRC",
            "B7_TrustOrEscalate",
            "B8_MultiExpert_score_avg",
            "B9_HG_CRC",
            "P1_Mondrian_CRC",
            "P2_Mondrian_Selective_LTT",
            "P3_Cascade_envelope_crc_sym",
            "Ref_Always_Tier2",
        ]
        if m in set(alpha_sweep_df["method_id"])
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=220)

    # Panel A: Total Cost per 1k evaluations vs Max Per-Group Expected Risk
    ax = axes[0]
    for m in focus:
        sub = alpha_sweep_df[alpha_sweep_df["method_id"] == m].sort_values("alpha_target")
        if m == "Ref_Always_Tier2":
            ax.scatter(
                sub["total_cost_per_1k_mean"].iloc[0],
                sub[risk_col].iloc[0],
                marker="*",
                s=220,
                color="black",
                zorder=6,
                label=SHORT_LABELS.get(m, m),
            )
            continue
        lw = 2.7 if m.startswith("P3_") else (2.1 if m.startswith("P") else 1.6)
        ls = "-" if m.startswith("P") else "--"
        ax.plot(
            sub["total_cost_per_1k_mean"],
            sub[risk_col],
            marker="o",
            linewidth=lw,
            linestyle=ls,
            color=PALETTE.get(m, None),
            label=SHORT_LABELS.get(m, m),
        )
    ax.set_xlabel("Total Evaluation Cost (USD per 1,000 items, incl. Human Escalations)", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title("A. Risk–Cost Pareto Frontier (Bottom-Left is Better)", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel B: Target alpha vs Achieved Max Per-Group Expected Risk (exact CRC theorem diagnostic!)
    ax2 = axes[1]
    alphas = sorted(alpha_sweep_df["alpha_target"].unique())
    ax2.plot(alphas, alphas, color="black", linestyle=":", linewidth=1.8, label="Exact CRC Bound (max_g E[R_g] = α)")
    for m in focus:
        if m == "Ref_Always_Tier2":
            continue
        sub = alpha_sweep_df[alpha_sweep_df["method_id"] == m].sort_values("alpha_target")
        lw = 2.7 if m.startswith("P3_") else (2.1 if m.startswith("P") else 1.5)
        ls = "-" if m.startswith("P") else "--"
        ax2.plot(
            sub["alpha_target"],
            sub[risk_col],
            marker="s",
            linewidth=lw,
            linestyle=ls,
            color=PALETTE.get(m, None),
            label=SHORT_LABELS.get(m, m),
        )
    ax2.fill_between(alphas, 0, alphas, color="#2ecc71", alpha=0.09)
    ax2.set_xlabel("Target Risk Budget α", fontsize=10)
    ax2.set_ylabel(ylabel, fontsize=10)
    ax2.set_title("B. Per-Group Risk Control Across Budgets (Shaded = Valid)", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.0, loc="upper left", frameon=True)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shift_and_robustness(
    id_df: pd.DataFrame,
    imbal_df: pd.DataFrame,
    ood_df: pd.DataFrame,
    *,
    alpha_target: float,
    out_path: Path,
    benchmark_title: str = "",
    id_label: str = "ID (In-Distribution)",
) -> Path:
    """Fig 4: Robustness under Subgroup Imbalance Shift & OOD Response-Model Shift."""
    methods = [
        m
        for m in [
            "B1_ZeroShot_Tier1",
            "B6_Global_CRC",
            "B7_TrustOrEscalate",
            "B9_HG_CRC",
            "P1_Mondrian_CRC",
            "P2_Mondrian_Selective_LTT",
            "P3_Cascade_envelope_crc_sym",
        ]
        if m in set(id_df["method_id"])
    ]

    regimes = [(id_label, id_df), ("Subgroup Imbalance (4×)", imbal_df)]
    if not ood_df.empty:
        regimes.append(("OOD Shift (Alpaca3-8B)", ood_df))

    risk_col = "max_expected_group_risk" if "max_expected_group_risk" in id_df.columns else "worst_group_risk_mean"
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=220)
    x = np.arange(len(methods))
    w = 0.78 / len(regimes)
    colors = ["#2980b9", "#e67e22", "#8e44ad"]

    for panel_idx, (col, ylabel, ptitle) in enumerate(
        [
            (risk_col, "Max Per-Group Expected Risk (max_g E[R_g])", "A. Worst-Group Risk Under Distribution Shift"),
            ("acceptance_rate_mean", "Auto-Acceptance Rate", "B. Auto-Acceptance Retention Under Shift"),
        ]
    ):
        ax = axes[panel_idx]
        for r_idx, (r_name, df) in enumerate(regimes):
            sdf = df.set_index("method_id")
            vals = [float(sdf.loc[m, col]) if m in sdf.index else 0.0 for m in methods]
            offset = (r_idx - (len(regimes) - 1) / 2.0) * w
            ax.bar(
                x + offset,
                vals,
                width=w * 0.92,
                label=r_name,
                color=colors[r_idx],
                edgecolor="black",
                linewidth=0.4,
                alpha=0.9,
            )
        if panel_idx == 0:
            ax.axhline(
                alpha_target,
                color="#c0392b",
                linestyle="--",
                linewidth=1.6,
                label=f"Target α = {alpha_target:.2f}",
            )
            ax.legend(fontsize=8.3, loc="upper right", frameon=True)
        else:
            ax.set_ylim(0.0, 1.18)
            ax.legend(fontsize=8.3, loc="upper right", ncol=len(regimes), frameon=True)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS.get(m, m) for m in methods], rotation=26, ha="right", fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ptitle, fontsize=11.5, fontweight="bold")

    prefix = f"{benchmark_title}: " if benchmark_title else ""
    fig.suptitle(
        f"{prefix}Robustness Under Subgroup Imbalance & Distribution Shift",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sample_efficiency(
    sample_eff_df: pd.DataFrame,
    *,
    alpha_target: float,
    title: str,
    out_path: Path,
) -> Path:
    """Fig 5: Calibration Sample Efficiency (n_g vs Max Per-Group Risk & Acceptance, showing local-support barrier)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=220)
    methods = list(sample_eff_df["method_id"].unique())
    n_barrier = int(np.ceil(1.0 / alpha_target) - 1)
    risk_col = "max_expected_group_risk" if "max_expected_group_risk" in sample_eff_df.columns else "worst_group_risk_mean"

    for m in methods:
        sub = sample_eff_df[sample_eff_df["method_id"] == m].sort_values("n_cal_per_group")
        color = PALETTE.get(m, None)
        label = SHORT_LABELS.get(m, m)
        lw = 2.5 if m.startswith("P") else 2.0
        ls = "-" if m.startswith("P") else "--"
        axes[0].plot(
            sub["n_cal_per_group"],
            sub[risk_col],
            marker="o",
            linewidth=lw,
            linestyle=ls,
            color=color,
            label=label,
        )
        axes[1].plot(
            sub["n_cal_per_group"],
            sub["acceptance_rate_mean"],
            marker="s",
            linewidth=lw,
            linestyle=ls,
            color=color,
            label=label,
        )

    axes[0].axhline(alpha_target, color="#c0392b", linestyle="--", linewidth=1.6, label=f"Target α = {alpha_target:.2f}")
    axes[0].axvline(n_barrier, color="#555555", linestyle=":", linewidth=1.5, label=f"Local-Support Floor (n_g = {n_barrier})")
    axes[1].axvline(n_barrier, color="#555555", linestyle=":", linewidth=1.5, label=f"Local-Support Floor (n_g = {n_barrier})")

    axes[0].axvspan(0, n_barrier, color="#e74c3c", alpha=0.06)
    axes[1].axvspan(0, n_barrier, color="#e74c3c", alpha=0.06)

    ymax0 = max(alpha_target * 1.4, float(sample_eff_df[risk_col].max()) * 1.25)
    axes[0].set_ylim(-0.003, ymax0)
    axes[0].set_xlim(left=max(0, int(sample_eff_df["n_cal_per_group"].min()) - 5))
    axes[1].set_xlim(left=max(0, int(sample_eff_df["n_cal_per_group"].min()) - 5))
    axes[1].set_ylim(-0.04, 1.05)

    axes[0].set_xlabel("Calibration Annotations per Group (n_g)", fontsize=10)
    axes[0].set_ylabel("Max Per-Group Expected Risk (max_g E[R_g])", fontsize=10)
    axes[0].set_title("A. Risk Validity Across Per-Group Calibration Size", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=8.0, loc="lower right", frameon=True)

    axes[1].set_xlabel("Calibration Annotations per Group (n_g)", fontsize=10)
    axes[1].set_ylabel("Auto-Acceptance Rate", fontsize=10)
    axes[1].set_title("B. Acceptance Phase Transition Across Local-Support Floor", fontsize=11.5, fontweight="bold")
    axes[1].legend(fontsize=8.0, loc="lower right", frameon=True)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cascade_routing_breakdown(
    per_group_df: pd.DataFrame,
    *,
    method_id: str,
    title: str,
    out_path: Path,
) -> Path:
    """Fig 6: Stacked bar chart of Tier-1 Accept / Tier-2 Escalate / Human Abstain per group."""
    sub = per_group_df[per_group_df["method_id"] == method_id].sort_values("group")
    if sub.empty:
        return out_path
    groups = list(sub["group"])
    t1 = sub["tier1_accept_rate_mean"].to_numpy()
    t2 = np.maximum(0.0, sub["acceptance_rate_mean"].to_numpy() - t1)
    hum = sub["human_escalate_rate_mean"].to_numpy()

    fig, ax = plt.subplots(figsize=(10.2, 4.9), dpi=220)
    x = np.arange(len(groups))
    ax.bar(x, t1 * 100, label="Stage 1: Tier-1 Auto-Accept (Vast.ai Qwen3-8B)", color="#27ae60", edgecolor="black", linewidth=0.4)
    ax.bar(x, t2 * 100, bottom=t1 * 100, label="Stage 2: Tier-2 Escalated Accept (OpenRouter Qwen3-235B)", color="#2980b9", edgecolor="black", linewidth=0.4)
    ax.bar(x, hum * 100, bottom=(t1 + t2) * 100, label="Stage 3: Human Abstention", color="#e74c3c", edgecolor="black", linewidth=0.4)

    for i in range(len(groups)):
        if t1[i] > 0.055:
            ax.text(i, t1[i] * 50, f"{t1[i]*100:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        if t2[i] > 0.055:
            ax.text(i, (t1[i] + t2[i] / 2) * 100, f"{t2[i]*100:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        if hum[i] > 0.055:
            ax.text(i, (t1[i] + t2[i] + hum[i] / 2) * 100, f"{hum[i]*100:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)

    ax.set_xticks(x)
    ax.set_xticklabels([_clean_group(g) for g in groups], fontsize=10)
    ax.set_ylabel("Routing Allocation (% of Subgroup Queries)", fontsize=10.5)
    ax.set_ylim(0, 103)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.8, frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

