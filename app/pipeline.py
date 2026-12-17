from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.catalog import build_catalog
from app.config import Settings
from app.embeddings import make_embedder
from app.intent import parse_intent
from app.llm import LLMClient
from app.narration import narrate
from app.ranking import select
from app.retrieval import Filters, InMemoryStore, QdrantStore, VectorStore
from app.safety import pre_filter
from app.schemas import (
    FeedbackRequest,
    GenerateRequest,
    Intent,
    PlaylistResponse,
    PlaylistTrack,
    RegenerateRequest,
    Track,
)
from app.sequencing import choose_arc, sequence

log = logging.getLogger("playlist")


@dataclass
class Record:
    playlist_id: str
    prompt: str
    intent: Intent
    track_ids: list[str]
    settings: dict[str, Any]
    target_sec: int
    track_count: int | None
    feedback: list[dict[str, str]] = field(default_factory=list)


class Pipeline:
    def __init__(self, s: Settings, llm: LLMClient | None) -> None:
        self.s, self.llm = s, llm
        self.tracks = build_catalog()
        self.by_id = {t.id: t for t in self.tracks}
        self.artists = sorted({t.artist for t in self.tracks})
        self.embedder = make_embedder(s.embedding_backend, s.embedding_cache_dir or None)
        self.store: VectorStore = (
            QdrantStore(s.qdrant_url, s.qdrant_api_key, self.tracks, self.embedder)
            if s.vector_store == "qdrant" and s.qdrant_url
            else InMemoryStore(self.tracks, self.embedder)
        )
        self.records: dict[str, Record] = {}

    # --- helpers ---------------------------------------------------------
    def _filters(self, i: Intent, settings: dict[str, Any], extra_exclude: set[str]) -> Filters:
        explicit_ok = bool(settings.get("explicit_ok", True)) and i.explicit_ok  # stricter of the two wins
        recent = set(settings.get("recently_played", []))
        banned_titles = {x.lower() for x in i.must_exclude_tracks}
        exclude_ids = recent | extra_exclude | {t.id for t in self.tracks if t.title.lower() in banned_titles}
        return Filters(
            explicit_ok=explicit_ok, instrumental_only=i.instrumental_only, languages=i.languages,
            region=str(settings.get("region", "ALL")), exclude_ids=exclude_ids,
            exclude_artists={a.lower() for a in i.must_exclude_artists}, exclude_genres=set(i.must_exclude_genres), era=i.era,
        )

    def _build(self, i: Intent, settings: dict[str, Any], target_sec: int, count: int | None,
               locked: list[str], extra_exclude: set[str]) -> tuple[list[Track], list[str]]:
        f = self._filters(i, settings, extra_exclude)
        liked = set(settings.get("liked_genres", []))
        chosen = select(self.store, self.by_id, i, self.s, f, target_sec=target_sec, track_count=count,
                        locked=locked, liked_genres=liked)
        applied = [f"explicit_ok={f.explicit_ok}", f"instrumental_only={f.instrumental_only}",
                   f"max_per_artist={self.s.max_per_artist}", f"region={f.region}"]
        if f.languages:
            applied.append(f"languages={','.join(f.languages)}")
        if i.must_exclude_genres:
            applied.append(f"excluded_genres={','.join(i.must_exclude_genres)}")
        if i.must_exclude_artists:
            applied.append(f"excluded_artists={','.join(i.must_exclude_artists)}")
        return sequence(chosen, choose_arc(i)), applied

    async def _respond(self, rec: Record, tracks: list[Track], applied: list[str], trace: str, src: str) -> PlaylistResponse:
        t0 = time.perf_counter()
        title, desc, reasons, used = await narrate(tracks, rec.intent, self.llm, self.s)
        log.info("stage=narrate ms=%d llm=%s", (time.perf_counter() - t0) * 1000, used, extra={"trace_id": trace})
        rec.track_ids = [t.id for t in tracks]
        self.records[rec.playlist_id] = rec
        assert all(t.id in self.by_id for t in tracks)  # invariant 2
        return PlaylistResponse(
            playlist_id=rec.playlist_id, title=title, description=desc,
            tracks=[
                PlaylistTrack(
                    track_id=t.id, position=n + 1, reason=reasons[t.id], title=t.title, artist=t.artist, genre=t.genre,
                    duration_sec=t.duration_sec, energy=t.energy, tempo=t.tempo, explicit=t.explicit,
                )
                for n, t in enumerate(tracks)
            ],
            constraints_applied=applied + [f"intent_source={src}", f"narration={'llm' if used else 'template'}"],
            trace_id=trace,
        )

    # --- public ops --------------------------------------------------------
    async def generate(self, req: GenerateRequest) -> PlaylistResponse:
        trace = uuid.uuid4().hex[:16]
        text, flags = pre_filter(req.prompt, self.s.max_prompt_chars)
        t0 = time.perf_counter()
        intent, src = await parse_intent(text, self.llm, self.s, self.artists)
        log.info("stage=parse ms=%d src=%s", (time.perf_counter() - t0) * 1000, src, extra={"trace_id": trace})
        if intent.clarifying_question or intent.contradiction or intent.confidence < self.s.confidence_threshold:
            q = intent.clarifying_question or "Could you tell me more about the mood, genre, or activity?"
            return PlaylistResponse(clarifying_question=q, constraints_applied=flags, trace_id=trace)
        minutes = req.target_minutes or intent.duration_target_min or self.s.default_minutes
        rec = Record(uuid.uuid4().hex[:12], text, intent, [], req.settings, minutes * 60, req.track_count)
        tracks, applied = self._build(intent, req.settings, rec.target_sec, req.track_count, [], set())
        if not tracks:
            return PlaylistResponse(clarifying_question="No tracks match those constraints. Want to relax one?",
                                    constraints_applied=applied + flags, trace_id=trace)
        return await self._respond(rec, tracks, applied + flags, trace, src)

    async def regenerate(self, pid: str, req: RegenerateRequest) -> PlaylistResponse:
        rec = self.records[pid]
        trace = uuid.uuid4().hex[:16]
        text, flags = pre_filter(f"{rec.prompt}. {req.instruction}", self.s.max_prompt_chars * 2)
        intent, src = await parse_intent(text, self.llm, self.s, self.artists)
        locked = [x for x in req.locked_track_ids if x in rec.track_ids]
        new = Record(pid, text, intent, [], rec.settings, rec.target_sec, rec.track_count, rec.feedback)
        tracks, applied = self._build(intent, rec.settings, rec.target_sec, rec.track_count, locked, set())
        return await self._respond(new, tracks, applied + flags + [f"locked={len(locked)}"], trace, src)

    async def feedback(self, pid: str, req: FeedbackRequest) -> PlaylistResponse | None:
        rec = self.records[pid]
        rec.feedback.append({"type": req.type, "track_id": req.track_id or ""})
        if req.type in ("replace", "skip") and req.track_id in rec.track_ids:
            idx = rec.track_ids.index(req.track_id)
            keep = [x for x in rec.track_ids if x != req.track_id]
            tracks, applied = self._build(rec.intent, rec.settings, rec.target_sec, len(rec.track_ids), keep,
                                          {req.track_id})
            new = [t for t in tracks if t.id not in keep]
            seq = [self.by_id[x] for x in keep]
            if new:
                seq.insert(idx, new[0])
            return await self._respond(rec, seq, applied, uuid.uuid4().hex[:16], "stored")
        return None
