import sqlite3
from pathlib import Path

from clipsmith.llm_runtime.models import LLMResponse


class TelemetryStore:
    def __init__(self, db_path: Path = Path("data/clipsmith.db")) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS model_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    retries INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def get_cached(self, cache_key: str) -> LLMResponse | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM llm_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row is None:
                return None
            return LLMResponse(
                text=str(row["response_text"]),
                model_name=str(row["model_name"]),
                provider=str(row["provider"]),
                prompt_tokens=int(row["prompt_tokens"]),
                completion_tokens=int(row["completion_tokens"]),
                latency_ms=0.1,
                cost_usd=0.0,
                cache_hit=True,
            )

    def set_cached(self, cache_key: str, resp: LLMResponse) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                (cache_key, model_name, provider, response_text, prompt_tokens, completion_tokens)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    resp.model_name,
                    resp.provider,
                    resp.text,
                    resp.prompt_tokens,
                    resp.completion_tokens,
                ),
            )

    def log_call(self, run_id: str, stage: str, resp: LLMResponse, retries: int = 0) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_calls
                (run_id, stage, provider, model_name, prompt_tokens, completion_tokens,
                 latency_ms, cost_usd, cache_hit, retries)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    stage,
                    resp.provider,
                    resp.model_name,
                    resp.prompt_tokens,
                    resp.completion_tokens,
                    resp.latency_ms,
                    resp.cost_usd,
                    1 if resp.cache_hit else 0,
                    retries,
                ),
            )
