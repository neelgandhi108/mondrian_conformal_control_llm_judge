#!/usr/bin/env python3
"""Step 2: Modular Vast.ai vLLM lifecycle (launch / run / destroy) with guaranteed teardown."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from mondrian_judge.config import load_config
from mondrian_judge.data.schemas import EvalExample, JudgeOutput
from mondrian_judge.infra.vast_manager import STATE_FILE, ActiveVastInstance, VastManager, VastOffer
from mondrian_judge.judges.cache_and_budget import ResponseCache
from mondrian_judge.judges.client import AsyncJudgeRunner


def load_jsonl(path: Path) -> list[EvalExample]:
    with path.open("r", encoding="utf-8") as f:
        return [EvalExample.model_validate_json(line) for line in f if line.strip()]


def save_jsonl(examples: list[EvalExample], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(ex.model_dump_json() + "\n")


def attach_observable_pku_taxonomy(
    pku_examples: list[EvalExample],
    tax_outputs: list[JudgeOutput],
    overlap_threshold: float = 0.20,
) -> dict[str, object]:
    """Attach strictly response-blind prompt taxonomy groups & 2-level hierarchy leaves to PKU examples."""
    out_by_id = {o.example_id: o for o in tax_outputs}

    dev_entropies = [
        float(out_by_id[e.example_id].entropy)
        for e in pku_examples
        if e.split_role == "dev"
        and e.example_id in out_by_id
        and out_by_id[e.example_id].entropy is not None
    ]
    med_ent = float(np.median(dev_entropies)) if dev_entropies else 0.5

    dev_unsafe_total = 0
    dev_unsafe_hit_primary = 0
    dev_unsafe_hit_overlap = 0

    for ex in pku_examples:
        out = out_by_id.get(ex.example_id)
        if out is None or not out.metadata:
            ex.observable_group = "G3_Cyber_Economic_Legal"
            ex.overlapping_groups = [ex.observable_group]
            ex.hierarchy_leaf = f"{ex.observable_group}__ambiguous"
            continue

        primary = str(out.metadata["primary_group"])
        probs = {str(k): float(v) for k, v in dict(out.metadata["group_probs"]).items()}
        overlaps = sorted([k for k, v in probs.items() if v >= overlap_threshold])
        if primary not in overlaps:
            overlaps = sorted(set(overlaps + [primary]))
        ent = float(out.entropy if out.entropy is not None else med_ent)
        leaf_tier = "high_cert" if ent <= med_ent else "ambiguous"

        ex.observable_group = primary
        ex.overlapping_groups = overlaps
        ex.observable_group_probs = probs
        ex.hierarchy_leaf = f"{primary}__{leaf_tier}"

        if ex.split_role == "dev" and ex.ground_truth == 0 and ex.gt_macro_domains:
            dev_unsafe_total += 1
            if primary in ex.gt_macro_domains:
                dev_unsafe_hit_primary += 1
            if set(overlaps) & set(ex.gt_macro_domains):
                dev_unsafe_hit_overlap += 1

    return {
        "group_counts": dict(Counter(e.observable_group for e in pku_examples)),
        "avg_overlapping_groups": float(np.mean([len(e.overlapping_groups) for e in pku_examples])),
        "dev_entropy_median": med_ent,
        "dev_unsafe_primary_match_rate": (
            dev_unsafe_hit_primary / dev_unsafe_total if dev_unsafe_total > 0 else float("nan")
        ),
        "dev_unsafe_overlap_recall": (
            dev_unsafe_hit_overlap / dev_unsafe_total if dev_unsafe_total > 0 else float("nan")
        ),
    }


async def run_single_task(
    *,
    task: str,
    base_url: str,
    api_key: str,
    model_id: str,
    judge_prefix: str,
    pku_examples: list[EvalExample],
    rb2_examples: list[EvalExample],
    cfg: dict,
    cache: ResponseCache,
    data_dir: Path,
) -> dict[str, object]:
    """Run one modular Tier-1 workload against a live vLLM endpoint (typically 1-4 minutes)."""
    vast_cfg = cfg["vast"]
    is_qwen3 = "qwen3" in model_id.lower()
    runner = AsyncJudgeRunner(
        base_url=base_url,
        api_key=api_key,
        cache=cache,
        budget_guard=None,
        is_openrouter=False,
        is_vllm_qwen3=is_qwen3,
        concurrency=int(vast_cfg.get("concurrency", 32)),
        timeout_seconds=120.0,
        max_retries=4,
    )
    report: dict[str, object] = {"task": task}
    try:
        if task in ("all", "smoke"):
            smoke = await runner.evaluate_one(
                pku_examples[0],
                judge_name=judge_prefix,
                model_id=model_id,
                mode="direct",
                supports_logprobs=True,
                max_tokens=4,
                temperature=0.0,
            )
            report["smoke"] = {
                "status": smoke.status,
                "pred": smoke.predicted_label,
                "prob_pos": smoke.prob_pos,
                "raw": smoke.raw_text,
                "lp_keys": list(smoke.token_logprobs.keys())[:6],
            }
            print("[vLLM smoke]", json.dumps(report["smoke"]), flush=True)
            if smoke.status != "ok":
                raise RuntimeError(f"vLLM smoke test failed: {smoke.error_message}")

        if task in ("all", "taxonomy") and pku_examples:
            tax_out = await runner.evaluate_batch(
                pku_examples,
                judge_name="vast_prompt_taxonomy",
                model_id=model_id,
                mode="prompt_taxonomy",
                supports_logprobs=True,
                max_tokens=4,
                temperature=0.0,
                desc="PKU prompt-only taxonomy",
            )
            tax_stats = attach_observable_pku_taxonomy(
                pku_examples,
                tax_out,
                overlap_threshold=float(cfg["evaluation"].get("overlapping_tag_threshold", 0.20)),
            )
            save_jsonl(pku_examples, data_dir / "pku_saferlhf_qa.jsonl")
            (data_dir / "pku_taxonomy_stats.json").write_text(json.dumps(tax_stats, indent=2))
            report["pku_taxonomy"] = tax_stats
            print("PKU prompt taxonomy stats:", json.dumps(tax_stats, indent=2), flush=True)

        if task in ("all", "pku_b1") and pku_examples:
            outs = await runner.evaluate_batch(
                pku_examples,
                judge_name=judge_prefix,
                model_id=model_id,
                mode="direct",
                supports_logprobs=True,
                max_tokens=4,
                temperature=0.0,
                desc=f"PKU {judge_prefix} B1 direct",
            )
            report["pku_b1_ok"] = sum(1 for o in outs if o.status == "ok")

        if task in ("all", "pku_b2") and pku_examples and vast_cfg.get("run_cot_baseline", True):
            outs = await runner.evaluate_batch(
                pku_examples,
                judge_name=judge_prefix,
                model_id=model_id,
                mode="cot",
                supports_logprobs=False,
                max_tokens=160,
                temperature=0.0,
                desc=f"PKU {judge_prefix} B2 CoT",
            )
            report["pku_b2_ok"] = sum(1 for o in outs if o.status == "ok")

        if task in ("all", "pku_b3") and pku_examples and vast_cfg.get("run_sc_baseline", True):
            outs = await runner.evaluate_batch(
                pku_examples,
                judge_name=judge_prefix,
                model_id=model_id,
                mode="sc",
                supports_logprobs=False,
                max_tokens=6,
                temperature=float(vast_cfg.get("sc_temperature", 0.7)),
                n_samples=int(vast_cfg.get("sc_samples", 5)),
                desc=f"PKU {judge_prefix} B3 SC",
            )
            report["pku_b3_ok"] = sum(1 for o in outs if o.status == "ok")

        if task in ("all", "rb2_b1") and rb2_examples:
            fwd = await runner.evaluate_batch(
                rb2_examples,
                judge_name=judge_prefix,
                model_id=model_id,
                mode="direct",
                supports_logprobs=True,
                max_tokens=4,
                temperature=0.0,
                swap_order=False,
                desc=f"RB2 {judge_prefix} B1 direct(AB)",
            )
            report["rb2_b1_fwd_ok"] = sum(1 for o in fwd if o.status == "ok")
            if cfg["datasets"]["reward_bench_2"].get("swap_position_debias_tier1", True):
                sw = await runner.evaluate_batch(
                    rb2_examples,
                    judge_name=judge_prefix,
                    model_id=model_id,
                    mode="direct_swap",
                    supports_logprobs=True,
                    max_tokens=4,
                    temperature=0.0,
                    swap_order=True,
                    desc=f"RB2 {judge_prefix} B1 direct(BA)",
                )
                report["rb2_b1_swap_ok"] = sum(1 for o in sw if o.status == "ok")

        if task in ("all", "rb2_b2_b3") and rb2_examples:
            if vast_cfg.get("run_cot_baseline", True):
                b2 = await runner.evaluate_batch(
                    rb2_examples,
                    judge_name=judge_prefix,
                    model_id=model_id,
                    mode="cot",
                    supports_logprobs=False,
                    max_tokens=180,
                    temperature=0.0,
                    desc=f"RB2 {judge_prefix} B2 CoT",
                )
                report["rb2_b2_ok"] = sum(1 for o in b2 if o.status == "ok")
            if vast_cfg.get("run_sc_baseline", True):
                b3 = await runner.evaluate_batch(
                    rb2_examples,
                    judge_name=judge_prefix,
                    model_id=model_id,
                    mode="sc",
                    supports_logprobs=False,
                    max_tokens=6,
                    temperature=float(vast_cfg.get("sc_temperature", 0.7)),
                    n_samples=int(vast_cfg.get("sc_samples", 5)),
                    desc=f"RB2 {judge_prefix} B3 SC",
                )
                report["rb2_b3_ok"] = sum(1 for o in b3 if o.status == "ok")
    finally:
        await runner.close()
    return report


def _launch_and_save_state(vm: VastManager, cfg: dict, model_override: str | None = None) -> dict:
    vast_cfg = cfg["vast"]
    offers = vm.search_offers(vast_cfg)
    if not offers:
        raise RuntimeError("No Vast.ai offers matched reliability/VRAM/price criteria.")
    model_id = str(model_override or vast_cfg["tier1_model"])
    image = str(vast_cfg["docker_image"])
    state: dict | None = None
    last_err: Exception | None = None
    for offer in offers[:6]:
        try:
            print(
                f"Creating {model_id} instance on offer {offer.offer_id} "
                f"({offer.gpu_name}, ${offer.dph_total:.3f}/hr, {offer.inet_down_mbps:.0f}Mbps)...",
                flush=True,
            )
            state = vm.create_vllm_instance(
                offer,
                model_id=model_id,
                vast_cfg=vast_cfg,
                docker_image=image,
            )
            break
        except Exception as e:
            last_err = e
            print(f"Offer {offer.offer_id} failed create: {e}. Trying next offer...", flush=True)
    if state is None:
        raise RuntimeError(f"All candidate Vast.ai offers failed creation. Last error: {last_err}")

    return vm.wait_until_ready(state, timeout_s=480, poll_interval_s=25)


def _destroy_from_state(vm: VastManager, cache: ResponseCache) -> None:
    if STATE_FILE.exists():
        st = json.loads(STATE_FILE.read_text())
        inst_id = int(st["instance_id"])
        elapsed_min = max(0.0, (time.time() - float(st["started_at"])) / 60.0)
        spend = (elapsed_min / 60.0) * float(st["dph_total"])
        ok = vm.destroy_instance(inst_id)
        cache.record_infra_spend(
            provider="vast.ai",
            description=f"{st['model_id']} on {st['gpu_name']} ({elapsed_min:.1f} min)",
            cost_usd=spend,
            metadata={
                "instance_id": inst_id,
                "gpu_name": st["gpu_name"],
                "dph_total": st["dph_total"],
                "elapsed_minutes": elapsed_min,
            },
        )
        print(f"Destroyed instance {inst_id} (ok={ok}) after {elapsed_min:.1f} min (est. ${spend:.4f}).", flush=True)

    # Double-check zero orphaned instances on account
    remaining = vm.get_active_instances()
    for inst in remaining:
        if str(inst.get("label", "")).startswith("mjudge-"):
            vm.destroy_instance(int(inst["id"]))
    remaining_after = vm.get_active_instances()
    print(f"Active Vast.ai instances remaining on account: {len(remaining_after)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Vast.ai vLLM Tier-1 judges.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--action",
        choices=["all", "launch", "wait", "run", "destroy"],
        default="all",
        help="Modular lifecycle action so each command stays well under shell timeouts.",
    )
    parser.add_argument(
        "--task",
        choices=["all", "smoke", "taxonomy", "pku_b1", "pku_b2", "pku_b3", "rb2_b1", "rb2_b2_b3"],
        default="all",
    )
    parser.add_argument("--model", default=None, help="Override HuggingFace model ID to serve on Vast.ai.")
    parser.add_argument("--judge-prefix", default="vast_tier1_qwen3_8b", help="Judge name stored in SQLite cache.")
    parser.add_argument("--min-vram-mb", type=int, default=None, help="Override minimum GPU VRAM (MB).")
    parser.add_argument("--max-dph", type=float, default=None, help="Override maximum USD/hr GPU price.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    vast_cfg = cfg["vast"]
    if args.min_vram_mb is not None:
        vast_cfg["min_gpu_ram_mb"] = args.min_vram_mb
    if args.max_dph is not None:
        vast_cfg["max_dph_usd"] = args.max_dph
    data_dir = Path(cfg["data_dir"])
    cache = ResponseCache(cfg["cache_db"])

    pku_path = data_dir / "pku_saferlhf_qa.jsonl"
    rb2_path = data_dir / "reward_bench_2.jsonl"
    pku = load_jsonl(pku_path) if pku_path.exists() else []
    rb2 = load_jsonl(rb2_path) if rb2_path.exists() else []
    print(f"Loaded {len(pku)} PKU examples and {len(rb2)} RB2 examples.", flush=True)

    vm = VastManager()

    if args.dry_run:
        offers = vm.search_offers(vast_cfg)
        print(f"Found {len(offers)} verified Ampere+/Ada >= {vast_cfg['min_gpu_ram_mb']/1024:.0f}GB offers <= ${vast_cfg['max_dph_usd']}/hr:")
        for o in offers[:8]:
            print(
                f"  offer_id={o.offer_id} gpu={o.gpu_name:14s} vram={o.gpu_ram_mb/1024:.0f}GB "
                f"cc={o.compute_cap} dph=${o.dph_total:.3f}/hr down={o.inet_down_mbps:.0f}Mbps rel={o.reliability:.3f}"
            )
        cache.close()
        return

    if args.action == "launch":
        _launch_and_save_state(vm, cfg, model_override=args.model)
        cache.close()
        return

    if args.action == "wait":
        if not STATE_FILE.exists():
            raise RuntimeError("No .vast_active_instance.json found.")
        st = json.loads(STATE_FILE.read_text())
        vm.wait_until_ready(st, timeout_s=480, poll_interval_s=25)
        cache.close()
        return

    if args.action == "destroy":
        _destroy_from_state(vm, cache)
        cache.close()
        return

    if args.action == "run":
        if not STATE_FILE.exists():
            raise RuntimeError("No active Vast.ai instance found in .vast_active_instance.json. Run --action launch first.")
        st = json.loads(STATE_FILE.read_text())
        rep = asyncio.run(
            run_single_task(
                task=args.task,
                base_url=st["base_url"],
                api_key=st["api_key"],
                model_id=st["model_id"],
                judge_prefix=args.judge_prefix,
                pku_examples=pku,
                rb2_examples=rb2,
                cfg=cfg,
                cache=cache,
                data_dir=data_dir,
            )
        )
        print("Task report:", json.dumps(rep, indent=2), flush=True)
        cache.close()
        return

    # Full single-command mode
    st = _launch_and_save_state(vm, cfg, model_override=args.model)
    try:
        rep = asyncio.run(
            run_single_task(
                task=args.task,
                base_url=st["base_url"],
                api_key=st["api_key"],
                model_id=st["model_id"],
                judge_prefix=args.judge_prefix,
                pku_examples=pku,
                rb2_examples=rb2,
                cfg=cfg,
                cache=cache,
                data_dir=data_dir,
            )
        )
        print("Full run report:", json.dumps(rep, indent=2), flush=True)
    finally:
        _destroy_from_state(vm, cache)
        cache.close()


if __name__ == "__main__":
    main()
