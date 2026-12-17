"""Deterministic mock catalog (400 tracks). Replace with your real catalog loader."""
from __future__ import annotations

import random

from app.schemas import Track

GENRES: dict[str, tuple[float, int, list[str], list[str]]] = {
    "lofi": (0.25, 80, ["chill", "focus", "calm"], ["study", "sleep"]),
    "jazz": (0.35, 95, ["calm", "romantic", "focus"], ["cooking", "study"]),
    "rock": (0.75, 125, ["energetic", "nostalgic"], ["drive", "workout"]),
    "pop": (0.65, 112, ["happy", "uplifting"], ["party", "drive"]),
    "hiphop": (0.70, 95, ["energetic", "dark"], ["workout", "party"]),
    "electronic": (0.80, 128, ["energetic", "uplifting"], ["workout", "party", "run"]),
    "classical": (0.20, 70, ["calm", "focus", "romantic"], ["study", "sleep"]),
    "ambient": (0.10, 60, ["calm", "dark"], ["sleep", "study"]),
    "indie": (0.50, 105, ["nostalgic", "sad", "happy"], ["drive", "cooking"]),
    "folk": (0.35, 90, ["sad", "nostalgic", "calm"], ["cooking", "drive"]),
    "bollywood": (0.65, 110, ["happy", "romantic", "uplifting"], ["party", "drive"]),
    "metal": (0.95, 150, ["dark", "energetic"], ["workout"]),
}
_SYL = ["ka", "lu", "mi", "ra", "so", "ve", "ti", "no", "ba", "zi", "ha", "de", "yu", "pe"]
_W1 = ["Midnight", "Rain", "Golden", "Paper", "Silent", "Neon", "Velvet", "Slow", "Electric", "Hollow", "Amber", "Distant"]
_W2 = ["Sunday", "Train", "Garden", "Signal", "Harbor", "Dreams", "Skyline", "Echoes", "Fever", "Letters", "Tide", "Static"]
_LANGS = ["en"] * 6 + ["hi", "bn", "es", "ko"]
_INSTR_GENRES = {"lofi", "classical", "ambient"}


def build_catalog(seed: int = 7) -> list[Track]:
    rng = random.Random(seed)
    genre_names = list(GENRES)
    artists = []
    for i in range(40):
        name = "".join(rng.choice(_SYL) for _ in range(3)).capitalize() + f" {rng.choice(['Quartet', 'Collective', 'Project', 'Band', 'Sound'])}"
        artists.append((name, genre_names[i % len(genre_names)], rng.choice(_LANGS)))
    tracks: list[Track] = []
    n = 0
    for artist, genre, lang in artists:
        e0, t0, moods, acts = GENRES[genre]
        for a in range(2):
            album = f"{rng.choice(_W1)} {rng.choice(_W2)}"
            for _ in range(5):
                n += 1
                instr = genre in _INSTR_GENRES or (genre == "jazz" and rng.random() < 0.5)
                tracks.append(
                    Track(
                        id=f"trk_{n:04d}",
                        title=f"{rng.choice(_W1)} {rng.choice(_W2)}",
                        artist=artist,
                        album=album,
                        genre=genre,
                        moods=sorted(set(rng.sample(moods, k=min(len(moods), rng.randint(1, 3))))),
                        activities=sorted(set(rng.sample(acts, k=min(len(acts), rng.randint(1, 2))))),
                        energy=round(min(1.0, max(0.0, e0 + rng.uniform(-0.12, 0.12))), 2),
                        tempo=int(t0 + rng.uniform(-12, 12)),
                        instrumental=instr,
                        explicit=genre in {"hiphop", "metal", "rock"} and rng.random() < 0.35,
                        language="en" if instr else lang,
                        duration_sec=int(rng.uniform(150, 300) + (60 if genre == "ambient" else 0)),
                        popularity=round(rng.random(), 2),
                        year=rng.randint(1985, 2025),
                        regions=["ALL"] if rng.random() > 0.05 else ["US"],
                    )
                )
    return tracks
