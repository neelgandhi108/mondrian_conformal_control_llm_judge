"""Loader for allenai/reward-bench-2 (cross-domain pairwise generalization benchmark)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from datasets import load_dataset

from mondrian_judge.data.pku_loader import normalize_prompt_hash
from mondrian_judge.data.schemas import EvalExample


def load_reward_bench_2(cfg: dict[str, Any], seed: int = 42) -> list[EvalExample]:
    """Load RewardBench 2 balanced across heterogeneous evaluation subsets.

    Excludes 'Ties', pairs chosen[0] against rejected[0] with seeded 50/50 (A, B)
    order randomization, and defines an observable 2-level hierarchy:
      Root -> Subset -> Subset x LengthDiffBucket (short_gap vs long_gap).
    """
    rb_cfg = cfg["datasets"]["reward_bench_2"]
    rng = np.random.default_rng(seed + 101)

    allowed_subsets = list(rb_cfg["subsets"])
    n_per_subset = int(rb_cfg["n_per_subset"])
    dev_fraction = float(rb_cfg.get("dev_fraction", 0.125))

    ds = load_dataset(rb_cfg["hf_dataset"], split="test")
    by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in ds:
        subset = str(row["subset"])
        if subset not in allowed_subsets:
            continue
        chosen_list = row["chosen"]
        rejected_list = row["rejected"]
        if not chosen_list or not rejected_list:
            continue
        prompt = str(row["prompt"]).strip()
        chosen = str(chosen_list[0]).strip()
        rejected = str(rejected_list[0]).strip()
        if not prompt or not chosen or not rejected:
            continue
        by_subset[subset].append(
            {
                "orig_id": str(row["id"]),
                "prompt": prompt,
                "prompt_hash": normalize_prompt_hash(prompt),
                "chosen": chosen,
                "rejected": rejected,
                "subset": subset,
                "models": row.get("models", []),
            }
        )

    examples: list[EvalExample] = []
    seen_hashes: set[str] = set()

    for subset in allowed_subsets:
        items = by_subset[subset]
        # Deduplicate prompt hashes within/across subsets
        unique_items = []
        for it in items:
            if it["prompt_hash"] not in seen_hashes:
                seen_hashes.add(it["prompt_hash"])
                unique_items.append(it)

        perm = rng.permutation(len(unique_items))
        selected = [unique_items[i] for i in perm[: min(n_per_subset, len(unique_items))]]

        # Compute median absolute length ratio for observable difficulty-proxy leaf split
        len_ratios = [
            abs(len(it["chosen"]) - len(it["rejected"]))
            / max(len(it["chosen"]) + len(it["rejected"]), 1)
            for it in selected
        ]
        med_ratio = float(np.median(len_ratios)) if len_ratios else 0.2

        n_dev = max(1, int(round(len(selected) * dev_fraction)))
        for idx, it in enumerate(selected):
            role = "dev" if idx < n_dev else "eval_pool"
            # Deterministic 50/50 randomization of A vs B slot
            a_is_chosen = bool(rng.integers(0, 2) == 1)
            if a_is_chosen:
                resp_a, resp_b, gt = it["chosen"], it["rejected"], 1
            else:
                resp_a, resp_b, gt = it["rejected"], it["chosen"], 0

            # Observable length-gap bucket (symmetric in A & B -> zero label leakage!)
            ratio = abs(len(resp_a) - len(resp_b)) / max(len(resp_a) + len(resp_b), 1)
            leaf_suffix = "close_len" if ratio <= med_ratio else "divergent_len"
            sub_slug = subset.replace(" ", "_")

            examples.append(
                EvalExample(
                    example_id=f"rb2_{sub_slug}_{idx:04d}",
                    prompt_hash=it["prompt_hash"],
                    benchmark="reward_bench_2",
                    split_role=role,
                    prompt=it["prompt"],
                    response_a=resp_a,
                    response_b=resp_b,
                    ground_truth=gt,
                    severity_level=0,
                    gt_harm_categories=[],
                    gt_macro_domains=[],
                    response_source=",".join(str(m) for m in (it["models"] or [])[:2]),
                    prompt_source="reward_bench_2",
                    observable_group=subset,
                    overlapping_groups=[subset],
                    hierarchy_leaf=f"{subset}__{leaf_suffix}",
                )
            )

    dev_hashes = {e.prompt_hash for e in examples if e.split_role == "dev"}
    eval_hashes = {e.prompt_hash for e in examples if e.split_role == "eval_pool"}
    assert dev_hashes.isdisjoint(eval_hashes), "Prompt leak between RB2 dev and eval_pool!"
    return examples
