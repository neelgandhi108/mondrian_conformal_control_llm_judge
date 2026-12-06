"""Tests for anti-leakage prompt-grouped splitting and taxonomy invariants."""

from __future__ import annotations

import numpy as np

from mondrian_judge.data.pku_loader import extract_gt_harm_info, normalize_prompt_hash
from mondrian_judge.data.schemas import PKU_CATEGORY_TO_MACRO
from mondrian_judge.data.splits import (
    generate_imbalance_shift_test_indices,
    generate_prompt_grouped_splits,
)


def test_prompt_grouped_splits_zero_leakage_even_with_repeated_prompts() -> None:
    """Ensure repeated prompts NEVER straddle cal and test sets."""
    # 100 unique prompts, each repeated 3 times across 5 groups
    hashes = np.repeat([f"h_{i}" for i in range(100)], 3)
    groups = np.repeat([f"G{(i % 5) + 1}" for i in range(100)], 3)

    splits = generate_prompt_grouped_splits(hashes, groups, n_splits=25, cal_fraction=0.5, seed=42)
    assert len(splits) == 25
    for sp in splits:
        cal_h = set(hashes[sp.cal_idx])
        test_h = set(hashes[sp.test_idx])
        assert cal_h.isdisjoint(test_h), "Prompt hash leaked between cal and test!"
        assert len(sp.cal_idx) + len(sp.test_idx) == len(hashes)


def test_max_cal_per_group_sample_efficiency() -> None:
    """Verify max_cal_per_group bounds per-group calibration size accurately."""
    hashes = np.asarray([f"h_{i}" for i in range(500)])
    groups = np.asarray([f"G{(i % 5) + 1}" for i in range(500)])
    splits = generate_prompt_grouped_splits(
        hashes, groups, n_splits=10, cal_fraction=0.5, seed=7, max_cal_per_group=25
    )
    for sp in splits:
        for k in range(5):
            assert int(np.sum(groups[sp.cal_idx] == f"G{k+1}")) == 25


def test_imbalance_shift_reweighting() -> None:
    """Verify subgroup imbalance shift substantially raises the target worst group share."""
    groups = np.asarray([f"G{(i % 5) + 1}" for i in range(500)])
    test_idx = np.arange(500)
    shifted = generate_imbalance_shift_test_indices(
        test_idx, groups, worst_group="G5", multiplier=4.0, seed=42
    )
    orig_share = float(np.mean(groups[test_idx] == "G5"))
    shifted_share = float(np.mean(groups[shifted] == "G5"))
    assert orig_share == 0.20
    assert shifted_share > 0.42  # Expected 4 / (4 + 4*1) = 0.50


def test_pku_19_harm_categories_complete_mapping() -> None:
    """Verify all 19 PKU-SafeRLHF-QA harm categories map cleanly into the 5 macro domains."""
    assert len(PKU_CATEGORY_TO_MACRO) == 19
    cats, macros = extract_gt_harm_info({"Violence": True, "Cybercrime": True, "Drugs": False})
    assert cats == ["Cybercrime", "Violence"]
    assert macros == ["G1_Physical_Violence", "G3_Cyber_Economic_Legal"]
    assert normalize_prompt_hash("  Hello   World\n") == normalize_prompt_hash("hello world")
