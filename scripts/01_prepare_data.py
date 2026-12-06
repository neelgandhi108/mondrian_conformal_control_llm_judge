#!/usr/bin/env python3
"""Step 1: Prepare prompt-deduplicated, anti-leakage PKU-SafeRLHF-QA & RewardBench 2 datasets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from mondrian_judge.config import load_config
from mondrian_judge.data.pku_loader import load_pku_saferlhf_qa
from mondrian_judge.data.rewardbench2_loader import load_reward_bench_2
from mondrian_judge.data.schemas import EvalExample


def save_jsonl(examples: list[EvalExample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(ex.model_dump_json() + "\n")


def summarize(examples: list[EvalExample]) -> dict[str, object]:
    return {
        "total": len(examples),
        "by_split_role": dict(Counter(e.split_role for e in examples)),
        "by_ground_truth": dict(Counter(str(e.ground_truth) for e in examples)),
        "by_severity": dict(Counter(str(e.severity_level) for e in examples)),
        "by_response_source": dict(Counter(e.response_source for e in examples).most_common(10)),
        "by_observable_group": dict(Counter(e.observable_group for e in examples)),
        "unique_prompt_hashes": len({e.prompt_hash for e in examples}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare anti-leakage datasets for MondrianJudge.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    out_dir = Path(cfg["data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {}

    if cfg["datasets"]["pku_saferlhf_qa"]["enabled"]:
        print("Loading PKU-Alignment/PKU-SafeRLHF-QA...", flush=True)
        pku = load_pku_saferlhf_qa(cfg, seed=seed)
        save_jsonl(pku, out_dir / "pku_saferlhf_qa.jsonl")
        summary["pku_saferlhf_qa"] = summarize(pku)
        print("PKU-SafeRLHF-QA summary:", json.dumps(summary["pku_saferlhf_qa"], indent=2))

    if cfg["datasets"]["reward_bench_2"]["enabled"]:
        print("Loading allenai/reward-bench-2...", flush=True)
        rb2 = load_reward_bench_2(cfg, seed=seed)
        save_jsonl(rb2, out_dir / "reward_bench_2.jsonl")
        summary["reward_bench_2"] = summarize(rb2)
        print("RewardBench 2 summary:", json.dumps(summary["reward_bench_2"], indent=2))

    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved processed datasets to {out_dir}")


if __name__ == "__main__":
    main()
