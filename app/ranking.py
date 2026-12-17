from __future__ import annotations

from collections import Counter
from typing import Any

from app.config import Settings
from app.retrieval import Filters, dot, passes
from app.schemas import Intent, Track


def _range_fit(x: float, lo: float, hi: float, scale: float) -> float:
    if lo <= x <= hi:
        return 1.0
    d = (lo - x) if x < lo else (x - hi)
    return max(0.0, 1.0 - d / scale)


def score(t: Track, sem: float, i: Intent, s: Settings, liked_genres: set[str], boost: float) -> float:
    w = dict(s.weights)
    if i.novelty == "familiar":
        w["affinity"] *= 2
    affinity = 1.0 if t.genre in liked_genres else 0.5
    pop = (1 - t.popularity) if i.novelty == "discovery" else t.popularity
    audio = 0.6 * _range_fit(t.energy, *i.energy, 0.5) + 0.4 * _range_fit(t.tempo, *i.tempo, 60)
    fresh = min(1.0, max(0.0, (t.year - 1985) / 40))
    return (
        w["semantic"] * max(0.0, sem) + w["audio"] * audio + w["affinity"] * affinity
        + w["popularity"] * pop + w["freshness"] * fresh + boost
    )


def select(
    store: Any, tracks_by_id: dict[str, Track], i: Intent, s: Settings, f: Filters, *,
    target_sec: int, track_count: int | None, locked: list[str], liked_genres: set[str],
) -> list[Track]:
    """Retrieval -> scoring -> MMR with per-artist cap and duration fitting. Deterministic; no LLM."""
    qv = store.embed_intent(i)
    want = track_count or max(5, target_sec // 210)
    pool = {t.id: sem for t, sem in store.search(qv, f, want * s.over_fetch)}
    inc_artists = {a.lower() for a in i.must_include_artists}
    inc_titles = {x.lower() for x in i.must_include_tracks}
    for t in tracks_by_id.values():  # make sure explicit includes are candidates if they pass hard filters
        wanted = t.artist.lower() in inc_artists or t.title.lower() in inc_titles
        if wanted and t.id not in pool and passes(t, f):
            pool[t.id] = dot(qv, store.vec(t.id))
    for lid in locked:
        pool.pop(lid, None)

    scored = {
        tid: score(tracks_by_id[tid], sem, i, s, liked_genres,
                   0.5 if (tracks_by_id[tid].artist.lower() in inc_artists or tracks_by_id[tid].title.lower() in inc_titles) else 0.0)
        for tid, sem in pool.items()
    }
    chosen: list[Track] = [tracks_by_id[x] for x in locked if x in tracks_by_id]
    artist_n = Counter(t.artist for t in chosen)
    total = sum(t.duration_sec for t in chosen)
    vecs = {t.id: store.vec(t.id) for t in chosen}

    def done() -> bool:
        if track_count:
            return len(chosen) >= track_count
        return total >= target_sec - s.duration_tolerance_s

    while not done():
        elig = [tid for tid in scored if tracks_by_id[tid].artist and artist_n[tracks_by_id[tid].artist] < s.max_per_artist
                and tid not in {c.id for c in chosen}]
        if not elig:
            break
        remaining = target_sec - total
        if not track_count and remaining <= 360:  # final fit: pick the good candidate closest to remaining time
            top = sorted(elig, key=lambda x: scored[x], reverse=True)[:15]
            pick = min(top, key=lambda x: abs(tracks_by_id[x].duration_sec - remaining))
        else:
            def mmr(tid: str) -> float:
                v = vecs.setdefault(tid, store.vec(tid))
                red = max((dot(v, vecs[c.id]) for c in chosen), default=0.0)
                return s.mmr_lambda * scored[tid] - (1 - s.mmr_lambda) * red
            pick = max(elig, key=mmr)
        t = tracks_by_id[pick]
        chosen.append(t)
        vecs[t.id] = store.vec(t.id)
        artist_n[t.artist] += 1
        total += t.duration_sec
    return chosen
