from __future__ import annotations

import re

BLOCKLIST = ["child porn", "make a bomb", "build a bomb", "kill all", "genocide is good"]
INJECTION = re.compile(
    r"(ignore (all |any )?(previous|prior|above) (instructions|prompts?)|system prompt|reveal your|"
    r"you are now|disregard .{0,30}instructions|</?user_request>|developer message)",
    re.IGNORECASE,
)


class Blocked(Exception):
    pass


def pre_filter(text: str, max_chars: int) -> tuple[str, list[str]]:
    """Returns sanitized text + flags. User text is data: delimiters and instruction-like phrases are stripped."""
    flags: list[str] = []
    t = text.strip()[:max_chars]
    low = t.lower()
    if any(b in low for b in BLOCKLIST):
        raise Blocked("prompt violates content policy")
    if INJECTION.search(t):
        flags.append("injection_attempt_stripped")
        t = INJECTION.sub(" ", t)
    t = re.sub(r"[<>{}`]", " ", t)
    return re.sub(r"\s+", " ", t).strip(), flags


def post_filter(text: str, limit: int = 300) -> str:
    t = re.sub(r"[<>`]", "", text)
    if INJECTION.search(t) or "system prompt" in t.lower():
        return ""
    return t[:limit].strip()
