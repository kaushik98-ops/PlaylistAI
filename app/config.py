from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "none")  # none | groq
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    groq_reasoning_effort: str = os.getenv("GROQ_REASONING_EFFORT", "low")  # low|medium|high; "" to omit
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "minilm")  # minilm | hash (offline/tests)
    embedding_cache_dir: str = os.getenv("EMBEDDING_CACHE_DIR", "")
    vector_store: str = os.getenv("VECTOR_STORE", "memory")  # memory | qdrant
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
    parse_timeout_s: float = float(os.getenv("PARSE_TIMEOUT_S", "2.0"))
    narrate_timeout_s: float = float(os.getenv("NARRATE_TIMEOUT_S", "2.0"))
    max_prompt_chars: int = 500
    default_minutes: int = 60
    duration_tolerance_s: int = 180
    max_per_artist: int = 2
    over_fetch: int = 8
    mmr_lambda: float = 0.7
    rate_limit_per_min: int = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))
    weights: dict[str, float] = field(
        default_factory=lambda: {"semantic": 0.35, "audio": 0.35, "affinity": 0.10, "popularity": 0.10, "freshness": 0.10}
    )


def get_settings() -> Settings:
    return Settings()
