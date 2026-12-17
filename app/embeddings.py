"""Embedding backends. Default: all-MiniLM-L6-v2 (384-d) via fastembed (ONNX, no torch)."""
from __future__ import annotations

import hashlib
import logging
import math
from typing import Protocol

from app.schemas import Intent, Track

log = logging.getLogger("playlist")
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class MiniLMEmbedder:
    name = "all-MiniLM-L6-v2"
    dim = 384

    def __init__(self, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding  # lazy: only needed for this backend

        self.model = TextEmbedding(model_name=MINILM, cache_dir=cache_dir)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_norm([float(x) for x in v]) for v in self.model.embed(texts)]


class HashEmbedder:
    """Offline/test backend: signed hashing over words. NOT semantic; used for tests and as a loud fallback."""

    name = "hash-256"
    dim = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in t.lower().replace(",", " ").split():
                d = hashlib.md5(w.encode()).digest()
                v[int.from_bytes(d[:4], "big") % self.dim] += 1.0 if d[4] % 2 == 0 else -1.0
            out.append(_norm(v) if any(v) else v)
        return out


def make_embedder(backend: str, cache_dir: str | None = None) -> Embedder:
    if backend == "hash":
        return HashEmbedder()
    try:
        return MiniLMEmbedder(cache_dir)
    except Exception as e:  # noqa: BLE001  missing package, no network on first run, corrupt cache...
        log.warning("MiniLM unavailable (%s); falling back to hash embedder. Retrieval quality will be degraded.", e)
        return HashEmbedder()


def track_text(t: Track) -> str:
    parts = [t.genre, *t.moods, "instrumental" if t.instrumental else "", "music for", *t.activities]
    return " ".join(p for p in parts if p)


def intent_text(i: Intent) -> str:
    if not (i.genres or i.moods or i.activities):
        return ""
    parts = [*i.genres, *i.moods, "instrumental" if i.instrumental_only else "", "music for", *i.activities]
    return " ".join(p for p in parts if p)
