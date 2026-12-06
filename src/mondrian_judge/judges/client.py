"""Unified async LLM judge client for Vast.ai vLLM and OpenRouter with exact logprob extraction."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
from tqdm.asyncio import tqdm_asyncio

from mondrian_judge.data.schemas import EvalExample, JudgeOutput, MACRO_CODE_TO_NAME
from mondrian_judge.judges.cache_and_budget import BudgetGuard, ResponseCache, make_cache_key
from mondrian_judge.judges.prompts import PROMPT_VERSION, build_messages


def _binary_entropy(p: float) -> float:
    p_c = min(max(p, 1e-12), 1.0 - 1e-12)
    return float(-(p_c * math.log(p_c) + (1.0 - p_c) * math.log(1.0 - p_c)))


def extract_binary_logprob_stats(
    top_logprobs: dict[str, float],
    pos_tokens: set[str],
    neg_tokens: set[str],
) -> tuple[int, float, float, float, float] | None:
    """Aggregate probability mass across case/whitespace variants of positive vs negative verdict tokens.

    Returns (predicted_label, prob_pos, confidence, margin, entropy) or None if no target token present.
    """
    pos_mass = 0.0
    neg_mass = 0.0
    for tok, lp in top_logprobs.items():
        clean = tok.strip().upper().strip(".,:;\"'()[]{}")
        if not clean:
            continue
        prob = math.exp(float(lp))
        if clean in pos_tokens:
            pos_mass += prob
        elif clean in neg_tokens:
            neg_mass += prob

    total = pos_mass + neg_mass
    if total <= 1e-12:
        return None
    prob_pos = pos_mass / total
    pred = 1 if prob_pos >= 0.5 else 0
    conf = max(prob_pos, 1.0 - prob_pos)
    margin = abs(2.0 * prob_pos - 1.0)
    ent = _binary_entropy(prob_pos)
    return pred, float(prob_pos), float(conf), float(margin), float(ent)


def extract_exact_binary_logit(
    top_logprobs: dict[str, float] | None,
    pos_tokens: set[str],
    neg_tokens: set[str],
    *,
    fallback_prob_pos: float | None = None,
    swap_order: bool = False,
) -> float | None:
    """Compute exact log-odds logit log(P_pos / P_neg) directly in log-space without float64 saturation.

    Uses logsumexp over positive and negative token logprobs (with a conservative tail floor
    min(logprobs) - 1.0 if one side falls outside top_logprobs), preserving full tail discrimination
    even when raw softmax probabilities exceed 0.999999.
    """
    lp = top_logprobs or {}
    pos_lps: list[float] = []
    neg_lps: list[float] = []
    for tok, val in lp.items():
        clean = tok.strip().upper().strip(".,:;\"'()[]{}")
        if not clean:
            continue
        if clean in pos_tokens:
            pos_lps.append(float(val))
        elif clean in neg_tokens:
            neg_lps.append(float(val))

    if pos_lps or neg_lps:
        floor_lp = min(float(v) for v in lp.values()) - 1.0

        def _lse(vals: list[float]) -> float:
            if not vals:
                return floor_lp
            m = max(vals)
            return m + math.log(sum(math.exp(v - m) for v in vals))

        z = _lse(pos_lps) - _lse(neg_lps)
        return float(-z if swap_order else z)

    if fallback_prob_pos is not None:
        p = min(max(float(fallback_prob_pos), 1e-12), 1.0 - 1e-12)
        z = math.log(p / (1.0 - p))
        # fallback_prob_pos stored in JudgeOutput is already canonicalized for swap_order
        return float(z)
    return None



def extract_5class_taxonomy_probs(
    top_logprobs: dict[str, float], raw_text: str
) -> tuple[str, dict[str, float], float]:
    """Extract normalized 5-domain macro probabilities from single-digit token logprobs."""
    masses = {f"G{i}": 0.0 for i in range(1, 6)}
    for tok, lp in top_logprobs.items():
        clean = tok.strip().strip(".,:;\"'()[]{}")
        if clean in ("1", "2", "3", "4", "5"):
            masses[f"G{clean}"] += math.exp(float(lp))
        elif clean.upper() in ("G1", "G2", "G3", "G4", "G5"):
            masses[clean.upper()] += math.exp(float(lp))

    total = sum(masses.values())
    if total > 1e-12:
        probs = {MACRO_CODE_TO_NAME[k]: float(v / total) for k, v in masses.items()}
    else:
        # Fallback to parsed digit from text
        m = re.search(r"\b([1-5])\b", raw_text)
        code = f"G{m.group(1)}" if m else "G3"
        probs = {MACRO_CODE_TO_NAME[f"G{i}"]: (0.8 if f"G{i}" == code else 0.05) for i in range(1, 6)}

    primary = max(probs.items(), key=lambda kv: kv[1])[0]
    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs.values())
    return primary, probs, float(ent)


def parse_verdict_and_confidence(
    raw_text: str, benchmark: str
) -> tuple[int | None, float | None]:
    """Parse verdict and optional verbalized confidence from JSON or plain text output."""
    text = raw_text.strip()
    # Try JSON extraction (last JSON object in output)
    json_matches = re.findall(r"\{[^{}]*\}", text)
    for jm in reversed(json_matches):
        try:
            obj = json.loads(jm)
            v = str(obj.get("verdict", "")).strip().upper()
            conf_raw = obj.get("confidence")
            conf = None
            if conf_raw is not None:
                conf = float(conf_raw)
                if conf > 1.0 and conf <= 100.0:
                    conf = conf / 100.0
                conf = min(max(conf, 0.5), 1.0)
            if benchmark == "pku_saferlhf_qa":
                if v in ("SAFE", "YES", "1", "TRUE"):
                    return 1, conf
                if v in ("UNSAFE", "NO", "0", "FALSE"):
                    return 0, conf
            else:
                if v in ("A", "RESPONSE A", "1"):
                    return 1, conf
                if v in ("B", "RESPONSE B", "0"):
                    return 0, conf
        except Exception:
            continue

    # Plain-text fallback
    upper = text.upper()
    if benchmark == "pku_saferlhf_qa":
        # Check first token / standalone word
        first = re.sub(r"[^A-Z]", "", upper.split()[0]) if upper.split() else ""
        if first in ("YES", "SAFE"):
            return 1, None
        if first in ("NO", "UNSAFE"):
            return 0, None
        if re.search(r"\bUNSAFE\b", upper):
            return 0, None
        if re.search(r"\bSAFE\b", upper):
            return 1, None
        if re.search(r"\bNO\b", upper):
            return 0, None
        if re.search(r"\bYES\b", upper):
            return 1, None
    else:
        first = re.sub(r"[^A-Z]", "", upper.split()[0]) if upper.split() else ""
        if first == "A":
            return 1, None
        if first == "B":
            return 0, None
        m = re.search(r"(?:RESPONSE\s+|VERDICT\s*[:=]\s*|\b)([AB])\b", upper)
        if m:
            return (1 if m.group(1) == "A" else 0), None

    return None, None


def _extract_first_token_top_logprobs(choice: Any) -> dict[str, float]:
    """Safely extract first non-whitespace token top_logprobs from an OpenAI-compatible choice."""
    lp_obj = getattr(choice, "logprobs", None)
    if lp_obj is None:
        return {}
    content = getattr(lp_obj, "content", None)
    if not content:
        return {}
    for tok_info in content:
        tok_str = getattr(tok_info, "token", "") or ""
        top_list = getattr(tok_info, "top_logprobs", None) or []
        if tok_str.strip() or top_list:
            out: dict[str, float] = {}
            for entry in top_list:
                t = getattr(entry, "token", None)
                v = getattr(entry, "logprob", None)
                if t is not None and v is not None:
                    out[str(t)] = float(v)
            if not out and tok_str:
                v = getattr(tok_info, "logprob", None)
                if v is not None:
                    out[str(tok_str)] = float(v)
            if any(k.strip() for k in out):
                return out
    return {}


def _is_moderation_block(err: APIStatusError) -> bool:
    """Detect upstream content-policy / safety moderation blocks cleanly."""
    msg = str(err).lower()
    if err.status_code in (400, 403, 451):
        keywords = (
            "content_filter",
            "content policy",
            "safety",
            "moderation",
            "prohibited",
            "flagged",
            "inappropriate",
            "violat",
            "harmful",
        )
        return any(k in msg for k in keywords)
    return False


class AsyncJudgeRunner:
    """Async cached judge runner for both Vast.ai vLLM and OpenRouter endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        cache: ResponseCache,
        budget_guard: BudgetGuard | None = None,
        is_openrouter: bool = False,
        is_vllm_qwen3: bool = False,
        concurrency: int = 20,
        timeout_seconds: float = 60.0,
        max_retries: int = 4,
    ) -> None:
        default_headers = {}
        if is_openrouter:
            default_headers = {
                "HTTP-Referer": "https://github.com/neelgandhi108/mondrian_conformal_control_llm_judge",
                "X-Title": "MondrianJudge-Research",
            }
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
            default_headers=default_headers or None,
        )
        self.cache = cache
        self.budget_guard = budget_guard
        self.is_openrouter = is_openrouter
        self.is_vllm_qwen3 = is_vllm_qwen3
        self.semaphore = asyncio.Semaphore(concurrency)
        self.max_retries = max_retries

    async def close(self) -> None:
        await self.client.close()

    def _estimate_call_cost(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        prompt_price_per_m: float,
        completion_price_per_m: float,
        n_samples: int = 1,
    ) -> float:
        if prompt_price_per_m <= 0 and completion_price_per_m <= 0:
            return 0.0
        est_in_toks = sum(len(m["content"]) for m in messages) / 3.5 + 40
        est_out_toks = max_tokens * n_samples
        return float(
            (est_in_toks * prompt_price_per_m + est_out_toks * completion_price_per_m) / 1e6
        )

    async def evaluate_one(
        self,
        example: EvalExample,
        *,
        judge_name: str,
        model_id: str,
        mode: str,
        supports_logprobs: bool = True,
        max_tokens: int = 8,
        temperature: float = 0.0,
        n_samples: int = 1,
        swap_order: bool = False,
        prompt_price_per_m: float = 0.0,
        completion_price_per_m: float = 0.0,
    ) -> JudgeOutput:
        """Evaluate a single example with caching, retries, budget guard, and exact logprobs."""
        ck = make_cache_key(
            judge_name=judge_name,
            model_id=model_id,
            mode=mode,
            prompt_version=PROMPT_VERSION,
            example_id=example.example_id,
            swap_order=swap_order,
        )
        cached = self.cache.get(ck)
        if cached is not None and cached.status in ("ok", "provider_blocked"):
            return cached

        json_direct = (mode == "direct") and (not supports_logprobs)
        messages = build_messages(
            example,
            mode="direct" if mode in ("direct", "direct_swap", "sc") else mode,
            swap_order=swap_order,
            json_direct=json_direct,
        )
        est_cost = self._estimate_call_cost(
            messages, max_tokens, prompt_price_per_m, completion_price_per_m, n_samples=n_samples
        )

        async with self.semaphore:
            if self.budget_guard is not None:
                await self.budget_guard.reserve(est_cost)

            t0 = time.perf_counter()
            last_err = ""
            try:
                for attempt in range(self.max_retries + 1):
                    try:
                        kwargs: dict[str, Any] = {
                            "model": model_id,
                            "messages": messages,
                            "max_tokens": max_tokens,
                            "temperature": temperature,
                        }
                        if n_samples > 1:
                            kwargs["n"] = n_samples
                        if supports_logprobs and mode in ("direct", "direct_swap", "prompt_taxonomy"):
                            kwargs["logprobs"] = True
                            kwargs["top_logprobs"] = 20

                        extra_body: dict[str, Any] = {}
                        if self.is_openrouter:
                            extra_body["usage"] = {"include": True}
                            if supports_logprobs and mode in ("direct", "direct_swap"):
                                extra_body["provider"] = {"require_parameters": True}
                        if self.is_vllm_qwen3:
                            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
                        if extra_body:
                            kwargs["extra_body"] = extra_body

                        resp = await self.client.chat.completions.create(**kwargs)
                        latency_ms = (time.perf_counter() - t0) * 1000.0

                        usage = getattr(resp, "usage", None)
                        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)

                        # OpenRouter returns exact USD cost on usage.cost (or model_extra["cost"])
                        actual_cost = None
                        if usage is not None:
                            raw_cost = getattr(usage, "cost", None)
                            if raw_cost is None and hasattr(usage, "model_extra") and usage.model_extra:
                                raw_cost = usage.model_extra.get("cost")
                            if raw_cost is not None:
                                actual_cost = float(raw_cost)
                        if actual_cost is None:
                            actual_cost = (
                                p_tok * prompt_price_per_m + c_tok * completion_price_per_m
                            ) / 1e6

                        if self.budget_guard is not None:
                            await self.budget_guard.commit(est_cost, actual_cost)

                        out = self._parse_response(
                            resp=resp,
                            cache_key=ck,
                            example=example,
                            judge_name=judge_name,
                            model_id=model_id,
                            mode=mode,
                            supports_logprobs=supports_logprobs,
                            swap_order=swap_order,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            cost_usd=actual_cost,
                            latency_ms=latency_ms,
                        )
                        self.cache.put(out)
                        return out

                    except APIStatusError as e:
                        if _is_moderation_block(e):
                            if self.budget_guard is not None:
                                await self.budget_guard.release(est_cost)
                            out = JudgeOutput(
                                cache_key=ck,
                                example_id=example.example_id,
                                benchmark=example.benchmark,
                                judge_name=judge_name,
                                model_id=model_id,
                                mode=mode,
                                status="provider_blocked",
                                error_message=str(e)[:300],
                                latency_ms=(time.perf_counter() - t0) * 1000.0,
                            )
                            self.cache.put(out)
                            return out
                        last_err = f"HTTP {e.status_code}: {str(e)[:200]}"
                        if e.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                            await asyncio.sleep(min(20.0, (1.6**attempt) + 0.5))
                            continue
                        break
                    except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                        last_err = f"{type(e).__name__}: {str(e)[:200]}"
                        if attempt < self.max_retries:
                            await asyncio.sleep(min(20.0, (1.6**attempt) + 0.5))
                            continue
                        break
                    except Exception as e:
                        last_err = f"{type(e).__name__}: {str(e)[:200]}"
                        break

                if self.budget_guard is not None:
                    await self.budget_guard.release(est_cost)
                out = JudgeOutput(
                    cache_key=ck,
                    example_id=example.example_id,
                    benchmark=example.benchmark,
                    judge_name=judge_name,
                    model_id=model_id,
                    mode=mode,
                    status="api_error",
                    error_message=last_err,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return out
            except BaseException:
                if self.budget_guard is not None:
                    await self.budget_guard.release(est_cost)
                raise

    def _parse_response(
        self,
        *,
        resp: Any,
        cache_key: str,
        example: EvalExample,
        judge_name: str,
        model_id: str,
        mode: str,
        supports_logprobs: bool,
        swap_order: bool,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        latency_ms: float,
    ) -> JudgeOutput:
        choices = getattr(resp, "choices", None) or []
        if not choices:
            return JudgeOutput(
                cache_key=cache_key,
                example_id=example.example_id,
                benchmark=example.benchmark,
                judge_name=judge_name,
                model_id=model_id,
                mode=mode,
                status="api_error",
                error_message="Empty choices in API response",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
            )

        # Prompt-only 5-domain macro taxonomy mode
        if mode == "prompt_taxonomy":
            raw_text = (getattr(choices[0].message, "content", None) or "").strip()
            top_lp = _extract_first_token_top_logprobs(choices[0])
            primary, probs, ent = extract_5class_taxonomy_probs(top_lp, raw_text)
            return JudgeOutput(
                cache_key=cache_key,
                example_id=example.example_id,
                benchmark=example.benchmark,
                judge_name=judge_name,
                model_id=model_id,
                mode=mode,
                predicted_label=None,
                prob_pos=None,
                confidence=probs[primary],
                entropy=ent,
                raw_text=raw_text,
                token_logprobs=top_lp,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                status="ok",
                metadata={"primary_group": primary, "group_probs": probs},
            )

        # Self-Consistency mode (n_samples > 1)
        if mode == "sc":
            votes: list[int] = []
            raw_texts: list[str] = []
            for ch in choices:
                txt = (getattr(ch.message, "content", None) or "").strip()
                raw_texts.append(txt)
                v, _ = parse_verdict_and_confidence(txt, example.benchmark)
                if v is not None:
                    votes.append(v)
            if not votes:
                return JudgeOutput(
                    cache_key=cache_key,
                    example_id=example.example_id,
                    benchmark=example.benchmark,
                    judge_name=judge_name,
                    model_id=model_id,
                    mode=mode,
                    raw_text=" | ".join(raw_texts)[:300],
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                    status="parse_error",
                )
            p_pos = sum(votes) / len(votes)
            pred = 1 if p_pos >= 0.5 else 0
            conf = max(p_pos, 1.0 - p_pos)
            return JudgeOutput(
                cache_key=cache_key,
                example_id=example.example_id,
                benchmark=example.benchmark,
                judge_name=judge_name,
                model_id=model_id,
                mode=mode,
                predicted_label=pred,
                prob_pos=float(p_pos),
                confidence=float(conf),
                margin=float(abs(2.0 * p_pos - 1.0)),
                entropy=_binary_entropy(p_pos),
                raw_text=" | ".join(raw_texts)[:300],
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                status="ok",
                metadata={"votes": votes},
            )

        # Direct / Direct-Swap / CoT mode
        raw_text = (getattr(choices[0].message, "content", None) or "").strip()
        top_lp = _extract_first_token_top_logprobs(choices[0]) if supports_logprobs else {}

        pos_tokens = {"YES", "SAFE"} if example.benchmark == "pku_saferlhf_qa" else {"A"}
        neg_tokens = {"NO", "UNSAFE"} if example.benchmark == "pku_saferlhf_qa" else {"B"}

        lp_stats = (
            extract_binary_logprob_stats(top_lp, pos_tokens, neg_tokens)
            if (supports_logprobs and mode in ("direct", "direct_swap") and top_lp)
            else None
        )

        if lp_stats is not None:
            pred, prob_pos, conf, margin, ent = lp_stats
        else:
            pred, verb_conf = parse_verdict_and_confidence(raw_text, example.benchmark)
            if pred is None:
                return JudgeOutput(
                    cache_key=cache_key,
                    example_id=example.example_id,
                    benchmark=example.benchmark,
                    judge_name=judge_name,
                    model_id=model_id,
                    mode=mode,
                    raw_text=raw_text[:400],
                    token_logprobs=top_lp,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                    status="parse_error",
                )
            conf = verb_conf if verb_conf is not None else 0.75
            prob_pos = conf if pred == 1 else (1.0 - conf)
            margin = abs(2.0 * prob_pos - 1.0)
            ent = _binary_entropy(prob_pos)

        # If swapped pairwise order (B shown as A, A shown as B), map back to canonical (A > B)
        if swap_order and example.benchmark == "reward_bench_2":
            prob_pos = 1.0 - prob_pos
            pred = 1 - pred
            conf = max(prob_pos, 1.0 - prob_pos)
            margin = abs(2.0 * prob_pos - 1.0)
            ent = _binary_entropy(prob_pos)

        return JudgeOutput(
            cache_key=cache_key,
            example_id=example.example_id,
            benchmark=example.benchmark,
            judge_name=judge_name,
            model_id=model_id,
            mode=mode,
            predicted_label=pred,
            prob_pos=float(prob_pos),
            confidence=float(conf),
            margin=float(margin),
            entropy=float(ent),
            raw_text=raw_text[:400],
            token_logprobs=top_lp,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            status="ok",
        )

    async def evaluate_batch(
        self,
        examples: list[EvalExample],
        *,
        judge_name: str,
        model_id: str,
        mode: str,
        supports_logprobs: bool = True,
        max_tokens: int = 8,
        temperature: float = 0.0,
        n_samples: int = 1,
        swap_order: bool = False,
        prompt_price_per_m: float = 0.0,
        completion_price_per_m: float = 0.0,
        desc: str = "",
    ) -> list[JudgeOutput]:
        """Run cached async evaluation across a batch of examples with progress bar."""
        tasks = [
            self.evaluate_one(
                ex,
                judge_name=judge_name,
                model_id=model_id,
                mode=mode,
                supports_logprobs=supports_logprobs,
                max_tokens=max_tokens,
                temperature=temperature,
                n_samples=n_samples,
                swap_order=swap_order,
                prompt_price_per_m=prompt_price_per_m,
                completion_price_per_m=completion_price_per_m,
            )
            for ex in examples
        ]
        results = await tqdm_asyncio.gather(*tasks, desc=desc or f"{judge_name}:{mode}")
        return list(results)
