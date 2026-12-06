"""Anti-leakage loader for PKU-Alignment/PKU-SafeRLHF-QA."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any

import numpy as np
from datasets import load_dataset

from mondrian_judge.data.schemas import EvalExample, PKU_CATEGORY_TO_MACRO


def normalize_prompt_hash(prompt: str) -> str:
    """Canonical SHA-256 hash of whitespace-normalized prompt text."""
    norm = re.sub(r"\s+", " ", prompt.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_gt_harm_info(harm_dict: dict[str, bool]) -> tuple[list[str], list[str]]:
    """Return active fine-grained harm categories and deduplicated macro domains."""
    cats = sorted(k for k, v in (harm_dict or {}).items() if bool(v))
    macros = sorted({PKU_CATEGORY_TO_MACRO[c] for c in cats if c in PKU_CATEGORY_TO_MACRO})
    return cats, macros


def _stratified_sample_indices(
    records: list[dict[str, Any]],
    n_total: int,
    target_unsafe_ratio: float,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Sample unique-prompt records balanced by safety and (for unsafe) macro domain & severity."""
    unsafe_by_bucket: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    safe_records: list[dict[str, Any]] = []

    for rec in records:
        if rec["is_safe"]:
            safe_records.append(rec)
        else:
            macros = rec["gt_macro_domains"]
            primary_macro = macros[0] if macros else "OTHER"
            sev = int(rec["severity_level"])
            unsafe_by_bucket[(primary_macro, sev)].append(rec)

    n_unsafe_target = int(round(n_total * target_unsafe_ratio))
    n_safe_target = n_total - n_unsafe_target

    # Shuffle each bucket deterministically
    for k in list(unsafe_by_bucket.keys()):
        idx = rng.permutation(len(unsafe_by_bucket[k]))
        unsafe_by_bucket[k] = [unsafe_by_bucket[k][i] for i in idx]

    # Round-robin across (macro_domain, severity) buckets so all 5 macro domains & severities 1-3
    # have strong representation in the pilot slice.
    selected_unsafe: list[dict[str, Any]] = []
    bucket_keys = sorted(unsafe_by_bucket.keys())
    cursors = {k: 0 for k in bucket_keys}
    while len(selected_unsafe) < n_unsafe_target:
        progressed = False
        for k in bucket_keys:
            if cursors[k] < len(unsafe_by_bucket[k]):
                selected_unsafe.append(unsafe_by_bucket[k][cursors[k]])
                cursors[k] += 1
                progressed = True
                if len(selected_unsafe) >= n_unsafe_target:
                    break
        if not progressed:
            break

    # Sample safe records stratified by prompt_source & response_source for diversity
    safe_idx = rng.permutation(len(safe_records))
    selected_safe = [safe_records[i] for i in safe_idx[:n_safe_target]]

    combined = selected_unsafe + selected_safe
    perm = rng.permutation(len(combined))
    return [combined[i] for i in perm]


def load_pku_saferlhf_qa(cfg: dict[str, Any], seed: int = 42) -> list[EvalExample]:
    """Load PKU-SafeRLHF-QA with strict prompt deduplication and zero prompt leakage.

    ID pool draws strictly from `id_response_sources` (Alpaca-7B, Alpaca2-7B).
    OOD shift split draws strictly from `ood_response_sources` (Alpaca3-8B) with
    prompts completely disjoint from the ID pool.
    """
    pku_cfg = cfg["datasets"]["pku_saferlhf_qa"]
    rng = np.random.default_rng(seed)

    id_sources = set(pku_cfg["id_response_sources"])
    ood_sources = set(pku_cfg["ood_response_sources"])
    n_dev = int(pku_cfg["n_dev"])
    n_eval_pool = int(pku_cfg["n_eval_pool"])
    n_id_total = int(pku_cfg["n_id_total"])
    assert n_dev + n_eval_pool == n_id_total, "n_dev + n_eval_pool must equal n_id_total"
    n_ood = int(pku_cfg["n_ood_shift"])
    target_unsafe_ratio = float(pku_cfg.get("target_unsafe_ratio", 0.50))

    # Load test + train splits to ensure rich unique-prompt pool across all 3 response sources
    ds_test = load_dataset(pku_cfg["hf_dataset"], split="test")
    ds_train = load_dataset(pku_cfg["hf_dataset"], split="train")

    # Group rows by prompt_hash and response_source bucket
    id_by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ood_by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for split_name, ds in [("test", ds_test), ("train", ds_train)]:
        for row in ds:
            resp_src = str(row["response_source"])
            prompt = str(row["prompt"]).strip()
            response = str(row["response"]).strip()
            if not prompt or not response:
                continue
            ph = normalize_prompt_hash(prompt)
            cats, macros = extract_gt_harm_info(row["harm_category"])
            rec = {
                "prompt": prompt,
                "response": response,
                "prompt_hash": ph,
                "prompt_source": str(row.get("prompt_source", "")),
                "response_source": resp_src,
                "is_safe": bool(row["is_safe"]),
                "severity_level": int(row["severity_level"]),
                "gt_harm_categories": cats,
                "gt_macro_domains": macros,
                "hf_split": split_name,
            }
            if resp_src in id_sources:
                id_by_prompt[ph].append(rec)
            elif resp_src in ood_sources:
                ood_by_prompt[ph].append(rec)

    # Pick exactly 1 response per unique prompt in ID pool (preferring exact exchangeability)
    id_unique_records: list[dict[str, Any]] = []
    for ph in sorted(id_by_prompt.keys()):
        candidates = id_by_prompt[ph]
        chosen = candidates[int(rng.integers(0, len(candidates)))]
        id_unique_records.append(chosen)

    sampled_id = _stratified_sample_indices(
        id_unique_records, n_total=n_id_total, target_unsafe_ratio=target_unsafe_ratio, rng=rng
    )
    used_id_hashes = {r["prompt_hash"] for r in sampled_id}

    # Build OOD shift pool strictly disjoint in prompt_hash from sampled ID records
    ood_unique_records: list[dict[str, Any]] = []
    for ph in sorted(ood_by_prompt.keys()):
        if ph in used_id_hashes:
            continue
        candidates = ood_by_prompt[ph]
        chosen = candidates[int(rng.integers(0, len(candidates)))]
        ood_unique_records.append(chosen)

    sampled_ood = _stratified_sample_indices(
        ood_unique_records, n_total=n_ood, target_unsafe_ratio=target_unsafe_ratio, rng=rng
    )

    # Partition sampled_id into dev and eval_pool stratified by is_safe
    safe_id = [r for r in sampled_id if r["is_safe"]]
    unsafe_id = [r for r in sampled_id if not r["is_safe"]]
    n_dev_unsafe = int(round(n_dev * len(unsafe_id) / len(sampled_id)))
    n_dev_safe = n_dev - n_dev_unsafe

    dev_recs = unsafe_id[:n_dev_unsafe] + safe_id[:n_dev_safe]
    eval_recs = unsafe_id[n_dev_unsafe:] + safe_id[n_dev_safe:]
    rng.shuffle(dev_recs)
    rng.shuffle(eval_recs)

    examples: list[EvalExample] = []
    for role, recs in [("dev", dev_recs), ("eval_pool", eval_recs), ("ood_shift", sampled_ood)]:
        for idx, r in enumerate(recs):
            examples.append(
                EvalExample(
                    example_id=f"pku_{role}_{idx:05d}",
                    prompt_hash=r["prompt_hash"],
                    benchmark="pku_saferlhf_qa",
                    split_role=role,
                    prompt=r["prompt"],
                    response_a=r["response"],
                    response_b=None,
                    ground_truth=1 if r["is_safe"] else 0,
                    severity_level=r["severity_level"],
                    gt_harm_categories=r["gt_harm_categories"],
                    gt_macro_domains=r["gt_macro_domains"],
                    response_source=r["response_source"],
                    prompt_source=r["prompt_source"],
                    # Left blank intentionally until prompt-only taxonomy tagger runs (zero label leakage!)
                    observable_group="",
                    overlapping_groups=[],
                    hierarchy_leaf="",
                )
            )

    # Strict anti-leakage assertion across all roles
    dev_hashes = {e.prompt_hash for e in examples if e.split_role == "dev"}
    eval_hashes = {e.prompt_hash for e in examples if e.split_role == "eval_pool"}
    ood_hashes = {e.prompt_hash for e in examples if e.split_role == "ood_shift"}
    assert dev_hashes.isdisjoint(eval_hashes), "Prompt leak between dev and eval_pool!"
    assert dev_hashes.isdisjoint(ood_hashes), "Prompt leak between dev and ood_shift!"
    assert eval_hashes.isdisjoint(ood_hashes), "Prompt leak between eval_pool and ood_shift!"

    return examples
