"""SQLite idempotent response cache and hard USD budget circuit-breaker."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from pathlib import Path

from mondrian_judge.data.schemas import JudgeOutput


class BudgetExceededError(RuntimeError):
    """Raised strictly before cumulative spend would exceed the configured USD hard cap."""


def make_cache_key(
    *,
    judge_name: str,
    model_id: str,
    mode: str,
    prompt_version: str,
    example_id: str,
    swap_order: bool = False,
) -> str:
    """Deterministic SHA-256 cache key for a judge evaluation request."""
    raw = f"{judge_name}|{model_id}|{mode}|{prompt_version}|{example_id}|swap={int(swap_order)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ResponseCache:
    """SQLite-backed idempotent cache for JudgeOutput records and spend ledger."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_tables()

    def _init_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS judge_outputs (
                cache_key TEXT PRIMARY KEY,
                example_id TEXT NOT NULL,
                benchmark TEXT NOT NULL,
                judge_name TEXT NOT NULL,
                model_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_judge_bench
                ON judge_outputs (benchmark, judge_name, mode);

            CREATE TABLE IF NOT EXISTS infra_spend (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT NOT NULL,
                description TEXT NOT NULL,
                cost_usd REAL NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def get(self, cache_key: str) -> JudgeOutput | None:
        row = self._conn.execute(
            "SELECT payload_json FROM judge_outputs WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        if row is None:
            return None
        return JudgeOutput.model_validate_json(row[0])

    def get_many(self, cache_keys: list[str]) -> dict[str, JudgeOutput]:
        if not cache_keys:
            return {}
        found: dict[str, JudgeOutput] = {}
        chunk_size = 500
        for i in range(0, len(cache_keys), chunk_size):
            chunk = cache_keys[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT cache_key, payload_json FROM judge_outputs WHERE cache_key IN ({placeholders})",
                chunk,
            ).fetchall()
            for ck, pj in rows:
                found[ck] = JudgeOutput.model_validate_json(pj)
        return found

    def put(self, out: JudgeOutput) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO judge_outputs
                (cache_key, example_id, benchmark, judge_name, model_id, mode, status, cost_usd, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                out.cache_key,
                out.example_id,
                out.benchmark,
                out.judge_name,
                out.model_id,
                out.mode,
                out.status,
                float(out.cost_usd),
                out.model_dump_json(),
                time.time(),
            ),
        )
        self._conn.commit()

    def list_by_judge(
        self, benchmark: str, judge_name: str, mode: str | None = None
    ) -> list[JudgeOutput]:
        if mode is not None:
            rows = self._conn.execute(
                "SELECT payload_json FROM judge_outputs WHERE benchmark=? AND judge_name=? AND mode=?",
                (benchmark, judge_name, mode),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT payload_json FROM judge_outputs WHERE benchmark=? AND judge_name=?",
                (benchmark, judge_name),
            ).fetchall()
        return [JudgeOutput.model_validate_json(r[0]) for r in rows]

    def total_api_cost_usd(self, exclude_local: bool = True) -> float:
        if exclude_local:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM judge_outputs WHERE judge_name NOT LIKE 'vast_%'"
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM judge_outputs"
            ).fetchone()
        return float(row[0] or 0.0)

    def record_infra_spend(self, provider: str, description: str, cost_usd: float, metadata: dict) -> None:
        self._conn.execute(
            "INSERT INTO infra_spend (provider, description, cost_usd, metadata_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (provider, description, float(cost_usd), json.dumps(metadata), time.time()),
        )
        self._conn.commit()

    def spend_summary(self) -> dict[str, object]:
        by_judge = self._conn.execute(
            """
            SELECT judge_name, mode, COUNT(*), SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN status='provider_blocked' THEN 1 ELSE 0 END),
                   COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0),
                   COALESCE(SUM(cost_usd), 0.0)
            FROM (
                SELECT judge_name, mode, status, cost_usd,
                       json_extract(payload_json, '$.prompt_tokens') AS prompt_tokens,
                       json_extract(payload_json, '$.completion_tokens') AS completion_tokens
                FROM judge_outputs
            )
            GROUP BY judge_name, mode
            ORDER BY judge_name, mode
            """
        ).fetchall()
        infra = self._conn.execute(
            "SELECT provider, description, cost_usd, metadata_json FROM infra_spend ORDER BY id"
        ).fetchall()
        return {
            "judges": [
                {
                    "judge_name": r[0],
                    "mode": r[1],
                    "total_calls": int(r[2]),
                    "ok_calls": int(r[3]),
                    "blocked_calls": int(r[4]),
                    "prompt_tokens": int(r[5]),
                    "completion_tokens": int(r[6]),
                    "cost_usd": float(r[7]),
                }
                for r in by_judge
            ],
            "infra": [
                {
                    "provider": r[0],
                    "description": r[1],
                    "cost_usd": float(r[2]),
                    "metadata": json.loads(r[3]),
                }
                for r in infra
            ],
        }

    def close(self) -> None:
        self._conn.close()


class BudgetGuard:
    """Async-safe USD spend tracker that aborts strictly before exceeding `hard_cap_usd`."""

    def __init__(self, hard_cap_usd: float, initial_spend_usd: float = 0.0) -> None:
        self.hard_cap_usd = float(hard_cap_usd)
        self.spent_usd = float(initial_spend_usd)
        self.reserved_usd = 0.0
        self._lock = asyncio.Lock()

    async def reserve(self, estimated_cost_usd: float) -> None:
        async with self._lock:
            projected = self.spent_usd + self.reserved_usd + float(estimated_cost_usd)
            if projected > self.hard_cap_usd:
                raise BudgetExceededError(
                    f"Budget circuit-breaker tripped: spent=${self.spent_usd:.4f} + "
                    f"reserved=${self.reserved_usd:.4f} + next=${estimated_cost_usd:.4f} "
                    f"> hard_cap=${self.hard_cap_usd:.4f}"
                )
            self.reserved_usd += float(estimated_cost_usd)

    async def commit(self, estimated_cost_usd: float, actual_cost_usd: float) -> None:
        async with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - float(estimated_cost_usd))
            self.spent_usd += float(actual_cost_usd)

    async def release(self, estimated_cost_usd: float) -> None:
        async with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - float(estimated_cost_usd))
