from __future__ import annotations

from app.schemas import Intent, Track


def choose_arc(i: Intent) -> str:
    a = set(i.activities)
    if "sleep" in a:
        return "wind_down"
    if a & {"workout", "run"}:
        return "build"
    if a & {"study"} or "focus" in i.moods:
        return "steady"
    return "mountain"


def sequence(tracks: list[Track], arc: str) -> list[Track]:
    if len(tracks) < 3:
        return list(tracks)
    by_energy = sorted(tracks, key=lambda t: (t.energy, t.tempo))
    if arc == "build":
        return by_energy
    if arc == "wind_down":
        return by_energy[::-1]
    if arc == "mountain":  # gentle ramp to a peak ~70% in, then come down
        up, down = by_energy[0::2], by_energy[1::2][::-1]
        return up + down
    # steady: nearest-neighbour walk on tempo/energy starting from the median track
    rest = by_energy[:]
    cur = rest.pop(len(rest) // 2)
    out = [cur]
    while rest:
        nxt = min(rest, key=lambda t: abs(t.tempo - cur.tempo) / 60 + abs(t.energy - cur.energy))
        rest.remove(nxt)
        out.append(nxt)
        cur = nxt
    return out
