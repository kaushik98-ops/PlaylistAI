from __future__ import annotations

import asyncio
import json

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.llm import LLMClient, LLMError
from app.prompts import load_prompt
from app.safety import post_filter
from app.schemas import Intent, Track


class _Item(BaseModel):
    track_id: str
    reason: str


class _Out(BaseModel):
    title: str
    description: str
    tracks: list[_Item]


def template_narration(tracks: list[Track], i: Intent) -> tuple[str, str, dict[str, str]]:
    vibe = " & ".join((i.moods + i.activities + i.genres)[:3]) or "Your"
    title = f"{vibe.title()} Mix"
    mins = sum(t.duration_sec for t in tracks) // 60
    desc = f"{len(tracks)} tracks, about {mins} minutes, sequenced to match your request."
    reasons = {t.id: f"{t.genre.title()} at energy {t.energy:.2f}, {t.tempo} BPM." for t in tracks}
    return title, desc, reasons


async def narrate(tracks: list[Track], i: Intent, llm: LLMClient | None, s: Settings) -> tuple[str, str, dict[str, str], bool]:
    """Returns (title, description, reasons, used_llm). Output IDs must be a subset of input IDs."""
    title, desc, reasons = template_narration(tracks, i)
    if llm is None:
        return title, desc, reasons, False
    system, _ = load_prompt("narrator")
    allowed = {t.id for t in tracks}
    payload = json.dumps(
        {"intent": {"moods": i.moods, "genres": i.genres, "activities": i.activities},
         "tracks": [{"track_id": t.id, "title": t.title, "artist": t.artist, "genre": t.genre,
                     "energy": t.energy, "tempo": t.tempo} for t in tracks]}
    )
    for _ in range(2):  # initial + one retry
        try:
            raw = await asyncio.wait_for(
                llm.complete_json(system=system, user=payload, temperature=0.6, timeout=s.narrate_timeout_s),
                timeout=s.narrate_timeout_s + 0.5,
            )
            out = _Out.model_validate(raw)
            if not {x.track_id for x in out.tracks} <= allowed:
                continue  # hallucinated ID -> retry once, then template
            llm_reasons = {x.track_id: post_filter(x.reason, 160) for x in out.tracks}
            merged = {tid: (llm_reasons.get(tid) or reasons[tid]) for tid in reasons}
            return post_filter(out.title, 80) or title, post_filter(out.description) or desc, merged, True
        except (TimeoutError, ValidationError, LLMError):
            continue
    return title, desc, reasons, False
