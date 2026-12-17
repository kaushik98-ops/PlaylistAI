from __future__ import annotations

from app.config import ROOT


def load_prompt(name: str, version: str = "v1") -> tuple[str, str]:
    path = ROOT / "prompts" / name / f"{version}.md"
    return path.read_text(encoding="utf-8"), f"{name}/{version}"
