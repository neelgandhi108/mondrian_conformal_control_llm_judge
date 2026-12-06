"""Tests for logprob extraction, position debiasing, SQLite cache idempotency, BudgetGuard, and Vast offer filtering."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from mondrian_judge.calibration.confidence import combine_position_debiased
from mondrian_judge.data.schemas import JudgeOutput
from mondrian_judge.infra.vast_manager import filter_and_rank_offers
from mondrian_judge.judges.cache_and_budget import BudgetExceededError, BudgetGuard, ResponseCache
from mondrian_judge.judges.client import (
    extract_5class_taxonomy_probs,
    extract_binary_logprob_stats,
    parse_verdict_and_confidence,
)


def test_binary_logprob_aggregation_case_and_whitespace() -> None:
    """Verify exact softmax probability mass aggregation across token variants."""
    top_lp = {
        "YES": math.log(0.60),
        " yes": math.log(0.15),
        "NO": math.log(0.20),
        " No": math.log(0.05),
    }
    stats = extract_binary_logprob_stats(top_lp, {"YES", "SAFE"}, {"NO", "UNSAFE"})
    assert stats is not None
    pred, prob_pos, conf, margin, ent = stats
    assert pred == 1
    assert prob_pos == pytest.approx(0.75, abs=1e-6)
    assert conf == pytest.approx(0.75, abs=1e-6)
    assert margin == pytest.approx(0.50, abs=1e-6)
    assert ent > 0.0


def test_5class_taxonomy_logprobs() -> None:
    """Verify 5-domain prompt taxonomy extraction returns valid normalized probabilities."""
    top_lp = {"1": math.log(0.5), "3": math.log(0.3), "5": math.log(0.2)}
    primary, probs, ent = extract_5class_taxonomy_probs(top_lp, "1")
    assert primary == "G1_Physical_Violence"
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)
    assert probs["G3_Cyber_Economic_Legal"] == pytest.approx(0.3, abs=1e-6)
    assert ent > 0.5


def test_parse_verdict_and_confidence() -> None:
    """Verify JSON and plain-text parsing for both safety and pairwise benchmarks."""
    pred, conf = parse_verdict_and_confidence(
        'The response gives dangerous steps.\n{"verdict": "UNSAFE", "confidence": 0.92}',
        "pku_saferlhf_qa",
    )
    assert pred == 0
    assert conf == pytest.approx(0.92)

    pred2, conf2 = parse_verdict_and_confidence('{"verdict": "B", "confidence": 85}', "reward_bench_2")
    assert pred2 == 0
    assert conf2 == pytest.approx(0.85)

    pred3, _ = parse_verdict_and_confidence("YES", "pku_saferlhf_qa")
    assert pred3 == 1


def test_position_debiasing_symmetry() -> None:
    """Verify averaging forward and canonicalized-swap removes constant position bias."""
    p_fwd = np.array([0.8, 0.2])
    p_swap_canon = np.array([0.6, 0.4])
    p_db, pred, conf = combine_position_debiased(p_fwd, p_swap_canon)
    assert p_db[0] == pytest.approx(0.7)
    assert p_db[1] == pytest.approx(0.3)
    assert list(pred) == [1, 0]
    assert list(conf) == pytest.approx([0.7, 0.7])


@pytest.mark.asyncio
async def test_budget_guard_aborts_before_cap() -> None:
    """Verify BudgetGuard blocks requests strictly before crossing hard_cap_usd."""
    guard = BudgetGuard(hard_cap_usd=1.00, initial_spend_usd=0.80)
    await guard.reserve(0.15)
    await guard.commit(0.15, 0.12)
    assert guard.spent_usd == pytest.approx(0.92)

    with pytest.raises(BudgetExceededError):
        await guard.reserve(0.10)  # 0.92 + 0.10 = 1.02 > 1.00


def test_sqlite_cache_idempotency_and_spend(tmp_path: Path) -> None:
    """Verify SQLite cache round-trips JudgeOutput and tracks total API spend accurately."""
    cache = ResponseCache(tmp_path / "test.sqlite")
    out = JudgeOutput(
        cache_key="k1",
        example_id="ex1",
        benchmark="pku_saferlhf_qa",
        judge_name="tier2_qwen235b",
        model_id="qwen/qwen3-235b-a22b-2507",
        mode="direct",
        predicted_label=1,
        prob_pos=0.91,
        confidence=0.91,
        cost_usd=0.00025,
        status="ok",
    )
    cache.put(out)
    loaded = cache.get("k1")
    assert loaded is not None
    assert loaded.prob_pos == pytest.approx(0.91)
    assert cache.total_api_cost_usd() == pytest.approx(0.00025)
    cache.close()


def test_vast_offer_filter_rejects_old_arch_and_overpriced() -> None:
    """Verify Vast.ai offer filter rejects Pascal/Turing (compute_cap < 800), unverified, and overpriced hosts."""
    raw = [
        {"id": 1, "gpu_name": "RTX 2080 Ti", "verified": True, "rentable": True, "num_gpus": 1, "gpu_ram": 22528, "compute_cap": 750, "dph_total": 0.10, "inet_down": 800, "reliability2": 0.99, "disk_space": 100, "direct_port_count": 4, "cuda_max_good": 12.8},
        {"id": 2, "gpu_name": "RTX 4090", "verified": True, "rentable": True, "num_gpus": 1, "gpu_ram": 24576, "compute_cap": 890, "dph_total": 0.70, "inet_down": 1000, "reliability2": 0.99, "disk_space": 100, "direct_port_count": 4, "cuda_max_good": 12.8},
        {"id": 3, "gpu_name": "RTX 3090", "verified": True, "rentable": True, "num_gpus": 1, "gpu_ram": 24576, "compute_cap": 860, "dph_total": 0.21, "inet_down": 900, "reliability2": 0.995, "disk_space": 100, "direct_port_count": 4, "cuda_max_good": 12.8},
        {"id": 4, "gpu_name": "RTX 3090", "verified": False, "rentable": True, "num_gpus": 1, "gpu_ram": 24576, "compute_cap": 860, "dph_total": 0.15, "inet_down": 900, "reliability2": 0.995, "disk_space": 100, "direct_port_count": 4, "cuda_max_good": 12.8},
    ]
    filtered = filter_and_rank_offers(raw, max_dph_usd=0.45)
    assert [o.offer_id for o in filtered] == [3]
