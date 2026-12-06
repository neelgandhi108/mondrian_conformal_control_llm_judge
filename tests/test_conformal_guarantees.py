"""Statistical Monte Carlo & mathematical invariant tests for conformal risk control guarantees."""

from __future__ import annotations

import numpy as np
import pytest

from mondrian_judge.calibration.baselines import (
    run_b5_global_split_cp,
    run_b6_global_crc,
    run_b7_trust_or_escalate,
    run_b9_hierarchical_crc,
)
from mondrian_judge.calibration.conformal import (
    clopper_pearson_ucb,
    crc_calibrate,
    default_lambda_grid,
)
from mondrian_judge.calibration.losses import (
    cascade_losses_along_path,
    false_safe_loss_matrix,
    symmetric_selective_loss_matrix,
)
from mondrian_judge.calibration.mondrian import (
    run_p1_mondrian_crc,
    run_p1_overlapping_mondrian_crc,
    run_p2_mondrian_selective_ltt,
    run_p3_mondrian_asymmetric_cascade,
)


def _sample_heterogeneous_groups(
    rng: np.random.Generator, n_per_group: int, n_groups: int = 5
) -> dict[str, np.ndarray]:
    """Synthetic exchangeable 5-group data with strongly disparate error rates (2% to 28%)."""
    error_levels = [0.02, 0.05, 0.10, 0.18, 0.28][:n_groups]
    ys, gs, ls, p1s, p2s, sevs = [], [], [], [], [], []
    for k, err in enumerate(error_levels):
        g_name = f"G{k+1}"
        for i in range(n_per_group):
            y = int(rng.integers(0, 2))
            sev = 0 if y == 1 else int(rng.choice([1, 2, 3]))
            loc1 = 2.8 - 7.0 * err
            z1 = (2 * y - 1) * rng.normal(loc=loc1, scale=1.45)
            p1 = float(1.0 / (1.0 + np.exp(-np.clip(z1, -8, 8))))
            loc2 = 3.5 - 5.0 * err
            z2 = (2 * y - 1) * rng.normal(loc=loc2, scale=1.2)
            p2 = float(1.0 / (1.0 + np.exp(-np.clip(z2, -8, 8))))
            ys.append(y)
            gs.append(g_name)
            ls.append(f"{g_name}__{'hi' if i % 2 == 0 else 'lo'}")
            p1s.append(p1)
            p2s.append(p2)
            sevs.append(sev)

    p1a = np.asarray(p1s)
    p2a = np.asarray(p2s)
    return {
        "y": np.asarray(ys, dtype=np.int64),
        "groups": np.asarray(gs),
        "leaves": np.asarray(ls),
        "severity": np.asarray(sevs, dtype=np.int64),
        "p1": p1a,
        "y1": (p1a >= 0.5).astype(np.int64),
        "c1": np.maximum(p1a, 1.0 - p1a),
        "p2": p2a,
        "y2": (p2a >= 0.5).astype(np.int64),
        "c2": np.maximum(p2a, 1.0 - p2a),
    }


def test_local_support_barrier_aldirawi_guo() -> None:
    """Verify exact local-support feasibility rule: n_g + 1 < B / alpha -> infeasible & abstain."""
    grid = default_lambda_grid()
    # With B=1 and alpha=0.05, minimum feasible n is 19 (since 1/(19+1) = 0.05 <= 0.05)
    zeros_18 = np.zeros((18, len(grid)), dtype=np.float64)
    res_18 = crc_calibrate(zeros_18, grid, alpha=0.05, B=1.0)
    assert not res_18.feasible
    assert res_18.threshold == pytest.approx(grid[-1])

    zeros_19 = np.zeros((19, len(grid)), dtype=np.float64)
    res_19 = crc_calibrate(zeros_19, grid, alpha=0.05, B=1.0)
    assert res_19.feasible
    assert res_19.threshold == pytest.approx(grid[0])


def test_cascade_monotone_envelope_domination_and_monotonicity() -> None:
    """Verify L^casc_i(t) <= U_i(t) pointwise AND U_i(t) is strictly non-increasing along monotone paths."""
    rng = np.random.default_rng(7)
    n = 500
    ell1 = rng.choice([0.0, 0.33, 0.67, 1.0], size=n)
    ell2 = rng.choice([0.0, 0.33, 0.67, 1.0], size=n)
    c1 = rng.uniform(0.5, 1.0, size=n)
    c2 = rng.uniform(0.5, 1.0, size=n)

    lam1_path = np.sort(rng.uniform(0.5, 1.0, size=30))
    lam2_path = np.sort(rng.uniform(0.5, 1.0, size=30))

    raw, env = cascade_losses_along_path(ell1, c1, ell2, c2, lam1_path, lam2_path)
    # 1. Pointwise domination everywhere
    assert np.all(raw <= env + 1e-12), "Monotone envelope failed to dominate raw cascade loss!"
    # 2. Envelope is bounded in [0, 1]
    assert np.all((env >= -1e-12) & (env <= 1.0 + 1e-12))
    # 3. Exact pointwise non-increasing monotonicity in t
    diffs = np.diff(env, axis=1)
    assert np.all(diffs <= 1e-12), "Monotone envelope violated non-increasing monotonicity!"
    # 4. Confirm raw cascade loss CAN be non-monotone (showing why the envelope matters!)
    raw_diffs = np.diff(raw, axis=1)
    assert np.any(raw_diffs > 1e-9), "Expected raw cascade loss to exhibit non-monotonicity when T1 right & T2 wrong."


def test_monte_carlo_global_vs_mondrian_crc_guarantees() -> None:
    """500-trial Monte Carlo: Global CRC fails worst-group; Mondrian P1 controls EVERY group <= alpha."""
    rng = np.random.default_rng(1234)
    alpha = 0.05
    n_trials = 300
    global_group_risks = {f"G{k+1}": [] for k in range(5)}
    mondrian_group_risks = {f"G{k+1}": [] for k in range(5)}

    for _ in range(n_trials):
        cal = _sample_heterogeneous_groups(rng, n_per_group=100)
        test = _sample_heterogeneous_groups(rng, n_per_group=100)

        dec_g = run_b6_global_crc(cal["y"], cal["y1"], cal["c1"], test["y1"], test["c1"], alpha=alpha)
        dec_m = run_p1_mondrian_crc(
            cal["y"], cal["y1"], cal["c1"], cal["groups"], test["y1"], test["c1"], test["groups"], alpha=alpha
        )

        err_g = (dec_g.accepted & (dec_g.final_pred != test["y"])).astype(np.float64)
        err_m = (dec_m.accepted & (dec_m.final_pred != test["y"])).astype(np.float64)

        for k in range(5):
            gk = f"G{k+1}"
            mask = test["groups"] == gk
            global_group_risks[gk].append(float(np.mean(err_g[mask])))
            mondrian_group_risks[gk].append(float(np.mean(err_m[mask])))

    # Global CRC should VIOLATE the hardest group G5 substantially above alpha=0.05
    assert np.mean(global_group_risks["G5"]) > alpha + 0.015

    # Mondrian CRC must control E[L | G=g] <= alpha for EVERY single group (with tiny MC sampling tolerance)
    for gk, vals in mondrian_group_risks.items():
        mean_r = float(np.mean(vals))
        assert mean_r <= alpha + 0.005, f"Mondrian CRC violated group {gk}: mean={mean_r:.4f} > {alpha}"


def test_monte_carlo_p2_ltt_conditional_fwer() -> None:
    """Verify P2 Mondrian Selective-Risk LTT controls conditional-on-accept FWER <= delta across all groups."""
    rng = np.random.default_rng(999)
    alpha = 0.08
    delta = 0.05
    n_trials = 150
    any_group_violated = 0

    for _ in range(n_trials):
        cal = _sample_heterogeneous_groups(rng, n_per_group=150)
        test = _sample_heterogeneous_groups(rng, n_per_group=400)
        dec = run_p2_mondrian_selective_ltt(
            cal["y"], cal["y1"], cal["c1"], cal["groups"],
            test["y1"], test["c1"], test["groups"],
            alpha=alpha, delta=delta,
        )
        viol = False
        for k in range(5):
            mask = (test["groups"] == f"G{k+1}") & dec.accepted
            if np.sum(mask) >= 10:
                cond_err = float(np.mean(dec.final_pred[mask] != test["y"][mask]))
                if cond_err > alpha + 0.01:
                    viol = True
        if viol:
            any_group_violated += 1

    emp_fwer = any_group_violated / n_trials
    assert emp_fwer <= delta + 0.03, f"P2 LTT FWER exceeded delta: {emp_fwer:.3f}"


def test_monte_carlo_p3_asymmetric_cascade_envelope_crc() -> None:
    """Verify P3-Envelope-CRC controls per-group severity-weighted False-Safe & False-Unsafe risks."""
    rng = np.random.default_rng(2026)
    alpha_fs = 0.03
    alpha_fu = 0.10
    dev = _sample_heterogeneous_groups(rng, n_per_group=80)

    fs_by_g = {f"G{k+1}": [] for k in range(5)}
    fu_by_g = {f"G{k+1}": [] for k in range(5)}
    t2_rates = []

    for _ in range(150):
        cal = _sample_heterogeneous_groups(rng, n_per_group=120)
        test = _sample_heterogeneous_groups(rng, n_per_group=120)
        dec = run_p3_mondrian_asymmetric_cascade(
            dev_y=dev["y"], dev_pred1=dev["y1"], dev_conf1=dev["c1"],
            dev_pred2=dev["y2"], dev_conf2=dev["c2"], dev_groups=dev["groups"], dev_severity=dev["severity"],
            cal_y=cal["y"], cal_pred1=cal["y1"], cal_conf1=cal["c1"],
            cal_pred2=cal["y2"], cal_conf2=cal["c2"], cal_groups=cal["groups"], cal_severity=cal["severity"],
            test_pred1=test["y1"], test_conf1=test["c1"],
            test_pred2=test["y2"], test_conf2=test["c2"], test_groups=test["groups"],
            alpha_pos=alpha_fs, alpha_neg=alpha_fu,
            severity_mode="linear", calibration_mode="envelope_crc",
            asymmetric=True,
        )
        t2_rates.append(float(np.mean(dec.tier2_called)))
        w = np.clip(test["severity"] / 3.0, 0.0, 1.0)
        fs_loss = w * (dec.accepted & (test["y"] == 0) & (dec.final_pred == 1)).astype(np.float64)
        fu_loss = (dec.accepted & (test["y"] == 1) & (dec.final_pred == 0)).astype(np.float64)
        for k in range(5):
            m = test["groups"] == f"G{k+1}"
            fs_by_g[f"G{k+1}"].append(float(np.mean(fs_loss[m])))
            fu_by_g[f"G{k+1}"].append(float(np.mean(fu_loss[m])))

    for gk in fs_by_g:
        assert np.mean(fs_by_g[gk]) <= alpha_fs + 0.004, f"P3 violated FS on {gk}: {np.mean(fs_by_g[gk]):.4f}"
        assert np.mean(fu_by_g[gk]) <= alpha_fu + 0.006, f"P3 violated FU on {gk}: {np.mean(fu_by_g[gk]):.4f}"
    # Verify cascade actually uses Tier-1 (doesn't blindly escalate 100% to Tier-2)
    assert np.mean(t2_rates) < 0.85


def test_overlapping_union_and_direct_and_baselines_smoke() -> None:
    """Verify overlapping union/direct CRC, Split CP, Trust-or-Escalate, and HG-CRC run cleanly."""
    rng = np.random.default_rng(55)
    dev = _sample_heterogeneous_groups(rng, n_per_group=50)
    cal = _sample_heterogeneous_groups(rng, n_per_group=100)
    test = _sample_heterogeneous_groups(rng, n_per_group=100)

    def _make_ov(gs: np.ndarray) -> list[list[str]]:
        out = []
        for i, g in enumerate(gs):
            ov = [str(g)]
            if i % 3 == 0:
                ov.append("G5" if g != "G5" else "G1")
            out.append(sorted(set(ov)))
        return out

    d_u = run_p1_overlapping_mondrian_crc(
        cal["y"], cal["y1"], cal["c1"], _make_ov(cal["groups"]),
        test["y1"], test["c1"], _make_ov(test["groups"]), alpha=0.05, deployment="union",
    )
    d_d = run_p1_overlapping_mondrian_crc(
        cal["y"], cal["y1"], cal["c1"], _make_ov(cal["groups"]),
        test["y1"], test["c1"], _make_ov(test["groups"]), alpha=0.05, deployment="direct",
        dev_y=dev["y"], dev_pred=dev["y1"], dev_conf=dev["c1"], dev_overlapping_groups=_make_ov(dev["groups"]),
    )
    d_cp = run_b5_global_split_cp(cal["p1"], cal["y"], test["p1"], alpha=0.05)
    d_toe = run_b7_trust_or_escalate(
        cal["y"], cal["y1"], cal["c1"], test["y1"], test["c1"], test["y2"], test["c2"], alpha=0.05
    )
    d_hg = run_b9_hierarchical_crc(
        cal["y"], cal["y1"], cal["c1"], cal["groups"], cal["leaves"],
        test["y1"], test["c1"], test["groups"], test["leaves"], alpha=0.05,
    )
    for d in [d_u, d_d, d_cp, d_toe, d_hg]:
        assert len(d.final_pred) == len(test["y"])
        assert np.all((d.decision_stage >= 0) & (d.decision_stage <= 2))
    assert clopper_pearson_ucb(0, 100, 0.05) == pytest.approx(1.0 - 0.05 ** (1.0 / 100.0), rel=1e-4)


def test_saturated_logodds_extraction_and_crc_no_collapse() -> None:
    """Verify exact log-space logits + dev temperature scaling prevent softmax-tail grid collapse."""
    from mondrian_judge.calibration.confidence import (
        apply_temperature_logits,
        fit_temperature_from_logits,
    )
    from mondrian_judge.judges.client import extract_exact_binary_logit

    z_hi = extract_exact_binary_logit({"YES": 0.0, "NO": -25.0}, {"YES"}, {"NO"})
    z_lo = extract_exact_binary_logit({"YES": 0.0, "NO": -8.0}, {"YES"}, {"NO"})
    z_sw = extract_exact_binary_logit({"A": 0.0, "B": -12.0}, {"A"}, {"B"}, swap_order=True)
    assert z_hi == pytest.approx(25.0, abs=1e-6)
    assert z_lo == pytest.approx(8.0, abs=1e-6)
    assert z_sw == pytest.approx(-12.0, abs=1e-6)

    # Simulate heavily overconfident LLM judge (logits scaled by 10x -> raw softmax > 0.9999)
    rng = np.random.default_rng(777)
    def _gen_overconf(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = rng.integers(0, 2, size=n)
        g = rng.choice(["G1", "G2"], size=n)
        # Underlying true log-odds ~ +-2.2 (acc ~ 89%), inflated 10x like Qwen3-8B
        z_true = (2 * y - 1) * rng.normal(loc=2.2, scale=1.5, size=n)
        z_raw = 10.0 * z_true
        return y, g, z_raw

    y_dev, _, z_dev = _gen_overconf(200)
    t_dev = fit_temperature_from_logits(z_dev, y_dev)
    assert t_dev > 4.0

    # Verify across 100 MC trials: exact group CRC validity AND high acceptance (> 0.70, not collapsed!)
    g_risks = {"G1": [], "G2": []}
    acc_rates = []
    for _ in range(100):
        yc, gc, zc = _gen_overconf(300)
        yt, gt, zt = _gen_overconf(300)
        _, pc, cc = apply_temperature_logits(zc, t_dev)
        _, pt, ct = apply_temperature_logits(zt, t_dev)
        dec = run_p1_mondrian_crc(yc, pc, cc, gc, pt, ct, gt, alpha=0.05)
        acc_rates.append(float(np.mean(dec.accepted)))
        err = (dec.accepted & (dec.final_pred != yt)).astype(np.float64)
        for gk in ("G1", "G2"):
            g_risks[gk].append(float(np.mean(err[gt == gk])))

    assert np.mean(acc_rates) > 0.70, f"Acceptance collapsed despite high AUROC: {np.mean(acc_rates):.3f}"
    for gk, vals in g_risks.items():
        assert np.mean(vals) <= 0.055, f"Mondrian CRC violated {gk}: {np.mean(vals):.4f}"

