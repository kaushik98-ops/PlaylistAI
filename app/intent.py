from __future__ import annotations

import asyncio
import json
import re

from pydantic import ValidationError

from app import vocab
from app.config import Settings
from app.llm import LLMClient, LLMError
from app.prompts import load_prompt
from app.schemas import Intent


def heuristic_parse(text: str, known_artists: list[str]) -> Intent:
    """Deterministic non-LLM parser. Also the circuit-breaker fallback."""
    t = f" {text.lower()} "
    def pick(table: dict[str, list[str]]) -> list[str]:  # word-start matching: "work" must not match "workout"
        return [k for k, ws in table.items() if any(re.search(r"\b" + re.escape(w.strip()), t) for w in ws)]

    moods, acts, genres, langs = pick(vocab.MOODS), pick(vocab.ACTIVITIES), pick(vocab.GENRES), pick(vocab.LANGS)

    if "hi" in langs and not genres:
        genres = ["bollywood"]
    excl_genres: list[str] = []
    for g, words in vocab.GENRES.items():
        if any(re.search(rf"\b(no|without|not|exclude|except)\s+{re.escape(w)}", t) for w in words):
            excl_genres.append(g)
    genres = [g for g in genres if g not in excl_genres]

    inc_a, exc_a = [], []
    for a in known_artists:
        if a.lower() in t:
            (exc_a if re.search(rf"\b(no|without|not|exclude|except)\s+{re.escape(a.lower())}", t) else inc_a).append(a)

    instrumental = bool(re.search(r"(no|without)\s+(vocals|lyrics|singing)|instrumental", t))
    explicit_ok = not re.search(r"\b(no explicit|clean|family[- ]friendly|kid[- ]safe)\b", t)

    minutes = None
    if m := re.search(r"(\d+(?:\.\d+)?)\s*(min|minutes|hour|hours|hr|hrs)\b", t):
        v = float(m.group(1))
        minutes = int(v * 60) if m.group(2).startswith(("hour", "hr")) else int(v)

    era = None
    if m := re.search(r"\b(19)?(\d0)s\b", t):
        d = int(m.group(2))
        start = 1900 + d if d >= 50 else 2000 + d
        era = (start, start + 9)

    energy, tempo = (0.0, 1.0), (40, 200)
    if "energetic" in moods or "workout" in acts or "run" in acts:
        energy, tempo = (0.6, 1.0), (100, 200)
    elif "calm" in moods or "chill" in moods or "focus" in moods or "sleep" in acts:
        energy = (0.0, 0.45)
    if "sleep" in acts:
        energy, tempo = (0.0, 0.3), (40, 90)

    if ("workout" in acts or "run" in acts) and "energetic" not in moods:
        moods.append("energetic")
    moods_set = set(moods)
    contradiction = None
    acts_set = set(acts)
    for a, b in vocab.CONFLICTS:
        if (moods_set & a or acts_set & a) and (moods_set & b or acts_set & b):
            contradiction = "Request mixes calm/sleep with high-energy intent."
    dims = sum(bool(x) for x in (moods, acts, genres))
    confidence = round(min(1.0, 0.2 + 0.25 * dims + (0.1 if minutes else 0)), 2)
    clarify = None
    if contradiction:
        clarify = "That mixes relaxing and high-energy cues. Which vibe do you want: calm or energetic?"
    elif dims == 0:
        clarify = "What mood, genre, or activity is this playlist for?"

    return Intent(
        moods=moods, genres=genres, activities=acts, energy=energy, tempo=tempo, era=era, languages=langs,
        explicit_ok=explicit_ok, instrumental_only=instrumental, duration_target_min=minutes,
        must_include_artists=inc_a, must_exclude_artists=exc_a, must_exclude_genres=excl_genres,
        novelty="discovery" if re.search(r"discover|new music|something new", t) else "balanced",
        confidence=confidence, contradiction=contradiction, clarifying_question=clarify,
    )


async def parse_intent(text: str, llm: LLMClient | None, s: Settings, known_artists: list[str]) -> tuple[Intent, str]:
    """Returns (intent, source) where source is 'llm' or 'heuristic'."""
    if llm is not None:
        system, version = load_prompt("intent_parser")
        user = f"<user_request>{text}</user_request>"
        for _ in range(3):  # initial + max 2 validation retries
            try:
                raw = await asyncio.wait_for(
                    llm.complete_json(system=system, user=user, temperature=0.1, timeout=s.parse_timeout_s),
                    timeout=s.parse_timeout_s + 0.5,
                )
                return Intent.model_validate(raw), f"llm:{version}"
            except ValidationError as e:
                user += f"\n\nYour previous JSON failed validation: {json.dumps(e.errors(include_url=False), default=str)[:600]}. Return corrected JSON only."
            except (TimeoutError, LLMError):
                break
    return heuristic_parse(text, known_artists), "heuristic"
