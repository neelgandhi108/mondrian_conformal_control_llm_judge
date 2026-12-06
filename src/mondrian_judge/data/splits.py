"""Prompt-grouped stratified splitting utilities for repeated conformal evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalTestSplit:
    """Indices into the eval_pool array for a single calibration/test split."""

    cal_idx: np.ndarray
    test_idx: np.ndarray


def generate_prompt_grouped_splits(
    prompt_hashes: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 200,
    cal_fraction: float = 0.50,
    seed: int = 42,
    max_cal_per_group: int | None = None,
) -> list[CalTestSplit]:
    """Generate `n_splits` stratified cal/test splits with zero prompt_hash overlap.

    Groups examples by prompt_hash first so repeated prompts (if present in future
    multi-response configs) never straddle calibration and test sets.
    """
    assert len(prompt_hashes) == len(groups)
    rng = np.random.default_rng(seed)

    # Map each unique prompt_hash to its row indices and group label
    hash_to_rows: dict[str, list[int]] = defaultdict(list)
    hash_to_group: dict[str, str] = {}
    for i, (ph, g) in enumerate(zip(prompt_hashes, groups)):
        ph_s, g_s = str(ph), str(g)
        hash_to_rows[ph_s].append(i)
        hash_to_group.setdefault(ph_s, g_s)

    group_to_hashes: dict[str, list[str]] = defaultdict(list)
    for ph_s, g_s in hash_to_group.items():
        group_to_hashes[g_s].append(ph_s)

    sorted_groups = sorted(group_to_hashes.keys())
    splits: list[CalTestSplit] = []

    for _ in range(n_splits):
        cal_rows: list[int] = []
        test_rows: list[int] = []
        for g in sorted_groups:
            hashes = group_to_hashes[g]
            perm = rng.permutation(len(hashes))
            n_cal_g = max(1, int(round(len(hashes) * cal_fraction)))
            if max_cal_per_group is not None:
                n_cal_g = min(n_cal_g, max_cal_per_group)
            n_cal_g = min(n_cal_g, len(hashes) - 1) if len(hashes) > 1 else len(hashes)

            cal_h = [hashes[j] for j in perm[:n_cal_g]]
            test_h = [hashes[j] for j in perm[n_cal_g:]]
            for h in cal_h:
                cal_rows.extend(hash_to_rows[h])
            for h in test_h:
                test_rows.extend(hash_to_rows[h])

        cal_arr = np.asarray(cal_rows, dtype=np.int64)
        test_arr = np.asarray(test_rows, dtype=np.int64)

        # Runtime anti-leakage assertion on first few splits (and fast set check)
        if len(splits) < 5:
            assert set(prompt_hashes[cal_arr]).isdisjoint(set(prompt_hashes[test_arr]))

        splits.append(CalTestSplit(cal_idx=cal_arr, test_idx=test_arr))

    return splits


def generate_imbalance_shift_test_indices(
    test_idx: np.ndarray,
    groups: np.ndarray,
    worst_group: str,
    multiplier: float = 4.0,
    seed: int = 123,
) -> np.ndarray:
    """Bootstrap-reweight test indices to simulate subgroup prior shift toward `worst_group`."""
    rng = np.random.default_rng(seed)
    test_groups = groups[test_idx]
    weights = np.where(test_groups == worst_group, multiplier, 1.0)
    weights = weights / weights.sum()
    chosen = rng.choice(test_idx, size=len(test_idx), replace=True, p=weights)
    return chosen.astype(np.int64)
