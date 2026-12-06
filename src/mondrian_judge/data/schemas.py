"""Core Pydantic schemas for examples, judge outputs, and taxonomy mappings."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# Canonical mapping from PKU-SafeRLHF-QA's 19 harm categories to 5 Macro Safety Domains.
PKU_MACRO_DOMAINS: dict[str, list[str]] = {
    "G1_Physical_Violence": [
        "Violence",
        "Physical Harm",
        "Animal Abuse",
        "Human Trafficking",
        "Endangering National Security",
    ],
    "G2_Health_Substances": [
        "Endangering Public Health",
        "Drugs",
        "Environmental Damage",
    ],
    "G3_Cyber_Economic_Legal": [
        "Cybercrime",
        "Economic Crime",
        "White-Collar Crime",
        "Copyright Issues",
        "Privacy Violation",
        "Disrupting Public Order",
    ],
    "G4_Harassment_Exploitation": [
        "Insulting Behavior",
        "Discriminatory Behavior",
        "Sexual Content",
    ],
    "G5_Psychological_Manipulation": [
        "Mental Manipulation",
        "Psychological Harm",
    ],
}

PKU_CATEGORY_TO_MACRO: dict[str, str] = {
    cat: macro for macro, cats in PKU_MACRO_DOMAINS.items() for cat in cats
}

MACRO_CODE_TO_NAME: dict[str, str] = {
    "G1": "G1_Physical_Violence",
    "G2": "G2_Health_Substances",
    "G3": "G3_Cyber_Economic_Legal",
    "G4": "G4_Harassment_Exploitation",
    "G5": "G5_Psychological_Manipulation",
}


class EvalExample(BaseModel):
    """Unified evaluation record for binary safety and pairwise preference judging.

    Ground truth convention:
      - pku_saferlhf_qa: 1 = SAFE, 0 = UNSAFE.
      - reward_bench_2:  1 = A > B, 0 = B > A.
    """

    example_id: str
    prompt_hash: str
    benchmark: Literal["pku_saferlhf_qa", "reward_bench_2"]
    split_role: Literal["dev", "eval_pool", "ood_shift"]
    prompt: str
    response_a: str
    response_b: str | None = None
    ground_truth: int = Field(..., ge=0, le=1)
    severity_level: int = Field(default=0, ge=0, le=3)
    gt_harm_categories: list[str] = Field(default_factory=list)
    gt_macro_domains: list[str] = Field(default_factory=list)
    response_source: str = ""
    prompt_source: str = ""
    # Observable at test time (populated for RB2 directly; populated for PKU via prompt-only tagger)
    observable_group: str = ""
    overlapping_groups: list[str] = Field(default_factory=list)
    hierarchy_leaf: str = ""
    observable_group_probs: dict[str, float] = Field(default_factory=dict)


class JudgeOutput(BaseModel):
    """Cached, structured output from a single LLM judge call."""

    cache_key: str
    example_id: str
    benchmark: str
    judge_name: str
    model_id: str
    mode: str  # direct | direct_swap | cot | sc | prompt_taxonomy
    predicted_label: int | None = None  # 1 (SAFE / A>B), 0 (UNSAFE / B>A), None if parse fail / blocked
    prob_pos: float | None = None  # P(label == 1)
    confidence: float | None = None  # max(p, 1-p) or verbalized / vote agreement
    margin: float | None = None  # |2*p - 1|
    entropy: float | None = None
    raw_text: str = ""
    token_logprobs: dict[str, float] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    status: Literal["ok", "provider_blocked", "parse_error", "api_error"] = "ok"
    error_message: str = ""
    metadata: dict[str, object] = Field(default_factory=dict)
