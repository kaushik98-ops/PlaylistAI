from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from app.embeddings import Embedder, intent_text, track_text
from app.schemas import Intent, Track


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class Filters:
    explicit_ok: bool = True
    instrumental_only: bool = False
    languages: list[str] = field(default_factory=list)
    region: str = "ALL"
    exclude_ids: set[str] = field(default_factory=set)
    exclude_artists: set[str] = field(default_factory=set)
    exclude_genres: set[str] = field(default_factory=set)
    era: tuple[int, int] | None = None


def passes(t: Track, f: Filters) -> bool:
    """Single source of truth for hard filters; applied in every store implementation."""
    return (
        (f.explicit_ok or not t.explicit)
        and (not f.instrumental_only or t.instrumental)
        and (not f.languages or t.language in f.languages or t.instrumental)
        and ("ALL" in t.regions or f.region in t.regions)
        and t.id not in f.exclude_ids
        and t.artist.lower() not in f.exclude_artists
        and t.genre not in f.exclude_genres
        and (f.era is None or f.era[0] <= t.year <= f.era[1])
    )


class VectorStore(Protocol):
    embedder: Embedder

    def search(self, vector: list[float], f: Filters, limit: int) -> list[tuple[Track, float]]: ...
    def vec(self, track_id: str) -> list[float]: ...
    def embed_intent(self, i: Intent) -> list[float]: ...


class InMemoryStore:
    def __init__(self, tracks: list[Track], embedder: Embedder) -> None:
        self.tracks, self.embedder = tracks, embedder
        self.vecs = dict(zip((t.id for t in tracks), embedder.embed([track_text(t) for t in tracks])))

    def embed_intent(self, i: Intent) -> list[float]:
        txt = intent_text(i)
        return self.embedder.embed([txt])[0] if txt else [0.0] * self.embedder.dim

    def search(self, vector: list[float], f: Filters, limit: int) -> list[tuple[Track, float]]:
        scored = [(t, dot(vector, self.vecs[t.id])) for t in self.tracks if passes(t, f)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def vec(self, track_id: str) -> list[float]:
        return self.vecs[track_id]


class QdrantStore:
    """Qdrant adapter (needs `pip install '.[qdrant]'`). Not tested against a live cluster: verify before relying on it.
    Collection name includes the embedding model + dim so switching models never mixes vector sizes."""

    def __init__(self, url: str, api_key: str, tracks: list[Track], embedder: Embedder) -> None:
        from qdrant_client import QdrantClient, models

        self.embedder = embedder
        self.by_id = {t.id: t for t in tracks}
        self.vecs = dict(zip((t.id for t in tracks), embedder.embed([track_text(t) for t in tracks])))
        self.collection = f"tracks_{embedder.name}_{embedder.dim}".replace("-", "_")
        self.client = QdrantClient(url=url, api_key=api_key or None)
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection, vectors_config=models.VectorParams(size=embedder.dim, distance=models.Distance.COSINE)
            )
            self.client.upsert(self.collection, points=[
                models.PointStruct(id=n, vector=self.vecs[t.id], payload={"track_id": t.id}) for n, t in enumerate(tracks)
            ])

    def embed_intent(self, i: Intent) -> list[float]:
        txt = intent_text(i)
        return self.embedder.embed([txt])[0] if txt else [0.0] * self.embedder.dim

    def search(self, vector: list[float], f: Filters, limit: int) -> list[tuple[Track, float]]:
        if not any(vector):  # no semantic signal: skip the vector query, let ranking use audio fit etc.
            return [(t, 0.0) for t in list(self.by_id.values()) if passes(t, f)][:limit]
        res = self.client.query_points(self.collection, query=vector, limit=limit * 3, with_payload=True)
        out = []
        for p in res.points:
            t = self.by_id[p.payload["track_id"]]  # type: ignore[index]
            if passes(t, f):
                out.append((t, p.score))
        return out[:limit]

    def vec(self, track_id: str) -> list[float]:
        return self.vecs[track_id]
