#!/usr/bin/env python3
"""Step 3: Run cached async OpenRouter Tier-2 & multi-expert judges with live USD circuit-breaker."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path

from mondrian_judge.config import load_config
from mondrian_judge.data.schemas import EvalExample
from mondrian_judge.judges.cache_and_budget import BudgetGuard, ResponseCache, make_cache_key
from mondrian_judge.judges.client import AsyncJudgeRunner
from mondrian_judge.judges.prompts import PROMPT_VERSION, build_messages


def load_jsonl(path: Path) -> list[EvalExample]:
    with path.open("r", encoding="utf-8") as f:
        return [EvalExample.model_validate_json(line) for line in f if line.strip()]


def estimate_uncached_cost(
    examples: list[EvalExample], judge_cfg: dict, cache: ResponseCache
) -> tuple[int, float]:
    keys = [
        make_cache_key(
            judge_name=judge_cfg["name"],
            model_id=judge_cfg["model_id"],
            mode="direct",
            prompt_version=PROMPT_VERSION,
            example_id=ex.example_id,
            swap_order=False,
        )
        for ex in examples
    ]
    cached = cache.get_many(keys)
    n_uncached = 0
    est_usd = 0.0
    p_in = float(judge_cfg["prompt_price_per_m"])
    p_out = float(judge_cfg["completion_price_per_m"])
    max_tok = int(judge_cfg["max_tokens"])
    json_direct = not bool(judge_cfg.get("supports_logprobs", True))
    for ex, ck in zip(examples, keys):
        if ck in cached and cached[ck].status in ("ok", "provider_blocked"):
            continue
        n_uncached += 1
        msgs = build_messages(ex, mode="direct", json_direct=json_direct)
        in_toks = sum(len(m["content"]) for m in msgs) / 3.5 + 40
        out_toks = min(max_tok, 24 if json_direct else 4)
        est_usd += (in_toks * p_in + out_toks * p_out) / 1e6
    return n_uncached, est_usd


async def run_all(
    cfg: dict,
    benchmarks: dict[str, list[EvalExample]],
    cache: ResponseCache,
    smoke_n: int | None,
    only_judges: set[str] | None = None,
    concurrency_override: int | None = None,
) -> None:
    or_cfg = cfg["openrouter"]
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not set.")

    hard_cap = float(cfg["budget"]["openrouter_hard_cap_usd"])
    initial_spent = cache.total_api_cost_usd(exclude_local=True)
    guard = BudgetGuard(hard_cap_usd=hard_cap, initial_spend_usd=initial_spent)
    print(f"OpenRouter BudgetGuard initialized: spent=${initial_spent:.4f} / hard_cap=${hard_cap:.2f}", flush=True)

    runner = AsyncJudgeRunner(
        base_url=str(or_cfg["base_url"]),
        api_key=api_key,
        cache=cache,
        budget_guard=guard,
        is_openrouter=True,
        is_vllm_qwen3=False,
        concurrency=int(concurrency_override or or_cfg.get("concurrency", 20)),
        timeout_seconds=float(or_cfg.get("timeout_seconds", 60)),
        max_retries=int(or_cfg.get("max_retries", 4)),
    )

    try:
        for jcfg in or_cfg["judges"]:
            if only_judges and str(jcfg["name"]) not in only_judges:
                continue
            for bname in jcfg["benchmarks"]:
                exs = benchmarks.get(bname, [])
                if not exs:
                    continue
                if smoke_n is not None:
                    exs = exs[:smoke_n]
                outs = await runner.evaluate_batch(
                    exs,
                    judge_name=str(jcfg["name"]),
                    model_id=str(jcfg["model_id"]),
                    mode="direct",
                    supports_logprobs=bool(jcfg.get("supports_logprobs", True)),
                    max_tokens=int(jcfg.get("max_tokens", 8)),
                    temperature=0.0,
                    prompt_price_per_m=float(jcfg["prompt_price_per_m"]),
                    completion_price_per_m=float(jcfg["completion_price_per_m"]),
                    desc=f"{bname} | {jcfg['name']}",
                )
                status_counts = Counter(o.status for o in outs)
                batch_cost = sum(o.cost_usd for o in outs)
                lp_ok = sum(1 for o in outs if o.status == "ok" and len(o.token_logprobs) > 0)
                print(
                    f"  [{bname} | {jcfg['name']}] statuses={dict(status_counts)} "
                    f"with_logprobs={lp_ok}/{len(outs)} batch_cost=${batch_cost:.4f} "
                    f"cum_api_spend=${guard.spent_usd:.4f}",
                    flush=True,
                )
    finally:
        await runner.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenRouter Tier-2 & multi-expert judges.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="Print projected tokens & USD spend without calling API.")
    parser.add_argument("--smoke", type=int, default=None, help="Run only first N items per benchmark as live smoke test.")
    parser.add_argument("--judge", action="append", default=None, help="Restrict to specific judge name(s); repeatable.")
    parser.add_argument("--concurrency", type=int, default=None, help="Override async concurrency.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["data_dir"])
    cache = ResponseCache(cfg["cache_db"])
    only_judges = set(args.judge) if args.judge else None

    benchmarks: dict[str, list[EvalExample]] = {}
    for bname in ["pku_saferlhf_qa", "reward_bench_2"]:
        p = data_dir / f"{bname}.jsonl"
        if p.exists():
            benchmarks[bname] = load_jsonl(p)

    total_est = 0.0
    print("=== OpenRouter Preflight Cost Estimate ===")
    for jcfg in cfg["openrouter"]["judges"]:
        if only_judges and str(jcfg["name"]) not in only_judges:
            continue
        for bname in jcfg["benchmarks"]:
            exs = benchmarks.get(bname, [])
            if args.smoke is not None:
                exs = exs[: args.smoke]
            n_unc, usd = estimate_uncached_cost(exs, jcfg, cache)
            total_est += usd
            print(
                f"  {bname:16s} | {jcfg['name']:20s} ({jcfg['model_id']:38s}) "
                f"uncached={n_unc:4d}/{len(exs):4d} est=${usd:.4f}"
            )
    already = cache.total_api_cost_usd(exclude_local=True)
    cap = float(cfg["budget"]["openrouter_hard_cap_usd"])
    print(f"Already spent: ${already:.4f} | Projected new: ${total_est:.4f} | Total: ${already+total_est:.4f} (Cap: ${cap:.2f})")

    if args.dry_run:
        cache.close()
        return

    asyncio.run(
        run_all(
            cfg,
            benchmarks,
            cache,
            smoke_n=args.smoke,
            only_judges=only_judges,
            concurrency_override=args.concurrency,
        )
    )
    print("\n=== Final Cached Spend Summary ===")
    print(json.dumps(cache.spend_summary(), indent=2))
    cache.close()


if __name__ == "__main__":
    main()
