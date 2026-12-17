from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Track(BaseModel):
    id: str
    title: str
    artist: str
    album: str
    genre: str
    moods: list[str]
    activities: list[str]
    energy: float
    tempo: int
    instrumental: bool
    explicit: bool
    language: str
    duration_sec: int
    popularity: float
    year: int
    regions: list[str]


class Intent(BaseModel):
    moods: list[str] = []
    genres: list[str] = []
    activities: list[str] = []
    energy: tuple[float, float] = (0.0, 1.0)
    tempo: tuple[int, int] = (40, 200)
    era: tuple[int, int] | None = None
    languages: list[str] = []
    explicit_ok: bool = True
    instrumental_only: bool = False
    duration_target_min: int | None = None
    must_include_artists: list[str] = []
    must_include_tracks: list[str] = []
    must_exclude_artists: list[str] = []
    must_exclude_tracks: list[str] = []
    must_exclude_genres: list[str] = []
    novelty: Literal["familiar", "balanced", "discovery"] = "balanced"
    confidence: float = Field(0.5, ge=0.0, le=1.0)
    contradiction: str | None = None
    clarifying_question: str | None = None

    @field_validator("energy", "tempo")
    @classmethod
    def _ordered(cls, v: tuple[float, float]) -> tuple[float, float]:
        if v[0] > v[1]:
            raise ValueError("range lo must be <= hi")
        return v


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    user_id: str | None = None
    target_minutes: int | None = Field(None, ge=5, le=600)
    track_count: int | None = Field(None, ge=1, le=100)
    settings: dict[str, Any] = {}


class PlaylistTrack(BaseModel):
    track_id: str
    position: int
    reason: str
    title: str | None = None
    artist: str | None = None
    genre: str | None = None
    duration_sec: int | None = None
    energy: float | None = None
    tempo: int | None = None
    explicit: bool = False


class PlaylistResponse(BaseModel):
    playlist_id: str | None = None
    title: str | None = None
    description: str | None = None
    tracks: list[PlaylistTrack] = []
    constraints_applied: list[str] = []
    clarifying_question: str | None = None
    trace_id: str


class FeedbackRequest(BaseModel):
    type: Literal["like", "skip", "replace", "thumbs_up", "thumbs_down"]
    track_id: str | None = None


class RegenerateRequest(BaseModel):
    instruction: str = Field(min_length=1)
    locked_track_ids: list[str] = []
