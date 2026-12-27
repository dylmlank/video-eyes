"""The four things Claude can do with a video: skim it, watch part closely, look at one moment, listen."""
from __future__ import annotations

import io
import math
import threading
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from . import media, motion, sheet, sound
from .media import Media, VideoError
from .motion import Scan, Step
from .sheet import BEAT, CAMERA, CUT, INK, SOUND, THING, Cell, Lane

MAX_FRAMES = 60       # frames in one close watch
MAX_BYTES = 660_000   # Claude Desktop refuses tool results near 1 MB once encoded
STILL = 0.03          # picture widths a second: slower than this reads as standing still
NAMES = "ABC"


@dataclass
class Result:
    text: str
    pictures: list[bytes] = field(default_factory=list)


def picture_tokens(w: int, h: int) -> int:
    return math.ceil(w / 28) * math.ceil(h / 28)


def tokens(r: Result) -> int:
    return len(r.text) // 3 + sum(picture_tokens(*Image.open(io.BytesIO(p)).size) for p in r.pictures)


def _finish(text: str, images: list[Image.Image]) -> Result:
    for q in (80, 70, 60, 48, 36):
        pics = [sheet.jpeg(i, q) for i in images]
        if sum(map(len, pics)) <= MAX_BYTES:
            break
    while sum(map(len, pics)) > MAX_BYTES:  # very busy pictures: smaller beats smeared
        images = [i.resize((round(i.width * 0.9), round(i.height * 0.9)), Image.LANCZOS) for i in images]
        pics = [sheet.jpeg(i, 48) for i in images]
    r = Result(text, pics)
    r.text += f"\n\nThis result used about {tokens(r):,} tokens."
    return r


# ---- wording -------------------------------------------------------------------------------------

def _way(x: float, y: float) -> str:
    ang = math.degrees(math.atan2(-y, x)) % 360
    return ("right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right")[round(ang / 45) % 8]


def _camera(pan: float, tilt: float, zoom: float, roll: float) -> str:
    out = []
    if math.hypot(pan, tilt) > STILL:
        out.append(f"moves {_way(pan, tilt)} {math.hypot(pan, tilt):.2f}")
    if abs(zoom) > 0.06:
        out.append(f"zooms {'in' if zoom > 0 else 'out'} {abs(zoom) * 100:.0f}%/s")
    if abs(roll) > 6:
        out.append(f"rolls {abs(roll):.0f} deg/s")
    return ", ".join(out) or "still"


def _place(x: float, y: float) -> str:
    v = "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else "middle"
    h = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "centre"
    return "centre" if (v, h) == ("middle", "centre") else f"{v} {h}"


def _nearest(t: float, times: list[float]) -> float | None:
    i = bisect_left(times, t)
    return min(times[max(0, i - 1):i + 1], key=lambda x: abs(x - t), default=None)


# ---- analysis, remembered per file ---------------------------------------------------------------

_lock = threading.Lock()
_memory: dict[tuple, object] = {}


def _remember(key: tuple, make):
    with _lock:
        if key in _memory:
            return _memory[key]
    value = make()
    with _lock:
        while len(_memory) > 40:
            _memory.pop(next(iter(_memory)))
        _memory[key] = value
    return value


def _whole(m: Media) -> tuple[Scan, sound.Sound, list]:
    """The light pass. Long videos are checked fewer times a second, and the text says so."""
    fps = min(m.fps, 30.0 if m.duration <= 900 else 15.0 if m.duration <= 2700 else 8.0)

    def make():
        with ThreadPoolExecutor(3) as pool:
            a = pool.submit(motion.scan, m, 0.0, None, fps)
            b = pool.submit(lambda: sound.analyse(media.audio(m)))
            c = pool.submit(sound.speech, m)
            return a.result(), b.result(), c.result()
    return _remember(("whole", m.key), make)


def _span(m: Media, start: float, end: float) -> tuple[float, float]:
    if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
        raise VideoError(f"The end ({end}) has to come after the start ({start}).")
    if start >= m.duration or start < 0:
        raise VideoError(f"That starts at {start:g} s, but the video runs from 0 to {m.duration:.2f} s.")
    return start, min(end, m.duration)


def _region(text: str) -> tuple[float, float, float, float] | None:
    if not text.strip():
        return None
    try:
        x, y, w, h = (float(p) for p in text.split(","))
    except ValueError:
        raise VideoError("region needs four numbers like 0.5,0,0.5,0.5 (left, top, width, height as shares of the picture).") from None
    if min(x, y) < 0 or min(w, h) < 0.02 or x + w > 1.001 or y + h > 1.001:
        raise VideoError("region has to stay inside the picture: left + width and top + height can be at most 1.")
    return x, y, w, h


# ---- pictures ------------------------------------------------------------------------------------

def _grab(m: Media, times: list[float], width: int) -> list[tuple[float, np.ndarray]]:
    def one(t):
        for back in (0, 0.1, 0.4, 1.0):  # the last frame can sit a little before the stated end
            for real, f in media.frames(m, min(m.fps, 30), max(0, t - back), max(0, t - back) + 0.3, width):
                return real, f
        return None
    with ThreadPoolExecutor(6) as pool:
        return [r for r in pool.map(one, times) if r]


def _strip(m: Media, s: Scan, snd: sound.Sound, talk, closer=()) -> Image.Image:
    a, b = s.start, s.end
    t = np.array([x.t for x in s.steps])
    cam = np.array([math.hypot(x.pan, x.tilt) + abs(x.zoom) / 2 for x in s.steps])
    sub = np.array([x.energy for x in s.steps]) - cam if len(t) else cam
    top = max(0.3, float(np.percentile(np.r_[cam, sub], 98))) if len(t) else 1
    keep = (snd.level_t >= a) & (snd.level_t <= b)
    lanes = [Lane("camera", t, cam / top, CAMERA), Lane("things moving", t, np.maximum(sub, 0) / top, THING)]
    if m.has_audio:
        lanes.append(Lane("loudness", snd.level_t[keep], (snd.level[keep] + 50) / 50, SOUND))
    inside = lambda v: [x for x in v if a <= x <= b]  # noqa: E731
    strong = sorted(snd.hits, key=lambda h: -h[1])[:150]
    return sheet.strip(a, b, lanes, {"cuts": s.cuts, "flashes": [f for f, _ in s.flashes], "beats": inside(snd.beats),
                                     "hits": inside([h for h, _ in strong])},
                       [(max(p, a), min(q, b)) for p, q, _ in talk if q > a and p < b], closer)


# ---- skim ----------------------------------------------------------------------------------------

def _phases(s: Scan) -> list[str]:
    """What the movement does over the whole video, a line per shot or stretch."""
    window = max(1.0, (s.end - s.start) / 45)
    edges = [s.start, *s.cuts, s.end]
    parts = []
    for a, b in zip(edges, edges[1:]):
        n = max(1, round((b - a) / window))
        parts += [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n, i == 0 and a != s.start) for i in range(n)]
    rows: list[list] = []
    for a, b, cut in parts:
        inside = [x for x in s.steps if a <= x.t < b]
        words = _summary(inside)
        if rows and not cut and rows[-1][2] == words:
            rows[-1][1] = b
        else:
            rows.append([a, b, words, cut])
    lines = [f"{a:7.2f}-{b:.2f}  {'[cut] ' if cut else ''}{words}" for a, b, words, cut in rows]
    if len(lines) > 110:
        lines = lines[:110] + [f"...and {len(lines) - 110} more stretches; watch() any part for detail"]
    return lines


def _summary(steps: list[Step]) -> str:
    if not steps:
        return "too short to measure"
    known = [x for x in steps if x.camera_known]
    mean = lambda k: float(np.mean([getattr(x, k) for x in known] or [0]))  # noqa: E731
    cam = _camera(mean("pan"), mean("tilt"), mean("zoom"), mean("roll"))
    if len(known) < (0.8 if cam == "still" else 0.5) * len(steps):  # what could not be measured may well have moved
        cam = "unclear"
    elif cam == "still" and np.mean([math.hypot(x.pan, x.tilt) for x in known]) > 2 * STILL:
        cam = "shakes or sways"
    subs = [b for x in steps for b in x.blobs]
    share = np.mean([bool(x.blobs) for x in steps])
    if share < 0.15:
        return f"camera {cam}; " + ("no separate thing measured moving" if cam == "unclear" else "little else measured moving")
    vx, vy = (float(np.mean([getattr(b, n) / max(b.speed, 1e-6) for b in subs])) for n in ("vx", "vy"))
    speed = float(np.median([b.speed for b in subs]))
    way = _way(vx, vy) if math.hypot(vx, vy) > 0.6 else "different ways"
    pace = "slowly" if speed < 0.15 else "steadily" if speed < 0.5 else "fast" if speed < 1.2 else "very fast"
    x, y = float(np.median([b.x for b in subs])), float(np.median([b.y for b in subs]))
    return f"camera {cam}; movement {way}, {pace} (mostly {_place(x, y)})"


def _file_trouble(s: Scan, m: Media) -> list[str]:
    out = []
    if s.seen_to < s.end - 0.5:
        out.append(f"- PICTURE STOPS at {s.seen_to:.2f} s of {m.duration:.2f}: there is nothing to see after that. "
                   "The file may be cut off, or only its sound runs on.")
    if s.busy:
        out.append("- TOO FAST TO TELL CUTS from movement at " + ", ".join(f"{a:.1f}-{b:.1f}" for a, b in s.busy[:20])
                   + " s: cuts there are missing from the list, or may be movement. Watch in short pieces and judge by the pictures.")
    if s.damaged:
        out.append("- DAMAGED FILE: some frames are broken, so pictures may be smeared or missing, and cuts there can be missed or be the damage itself.")
    return out


def _sync(s: Scan, snd: sound.Sound, fps: float) -> list[str]:
    beats = snd.beats if snd.sure else []
    grid, name = (beats, "beat") if beats else (snd.hits_at(), "sound hit")
    lines = []
    for t, what in sorted([(t, "cut") for t in s.cuts] + [(t, "flash or cutaway") for t, _ in s.flashes]):
        n = _nearest(t, grid)
        close = max(0.035, 1 / fps)
        hit = _nearest(t, snd.hits_at()) if beats else None
        if hit is not None and abs(t - hit) <= close < abs(t - n):  # what is heard on the cut matters more than the counted beat
            lines.append(f"{t:7.2f}  {what} is right on the sound hit at {hit:.2f} (nearest beat {n:.2f})")
            continue
        if n is None or abs(t - n) > (0.25 if beats else 0.2):
            if hit is not None and abs(t - hit) <= 0.1:
                lines.append(f"{t:7.2f}  {what} is {abs(t - hit):.2f} s {'late' if t > hit else 'early'} for the sound hit at {hit:.2f}, no beat near")
            elif beats:
                lines.append(f"{t:7.2f}  {what} has no beat or strong sound near it")
            continue
        off = t - n
        frames = abs(off) * fps
        other = min((b for b in beats if (b > n) == (off > 0) and b != n), key=lambda b: abs(b - t), default=None)
        if other is not None and abs(off) > close and abs(off) > 0.8 * abs(other - t):  # as far from both
            lines.append(f"{t:7.2f}  {what} is halfway between the beats at {min(n, other):.2f} and {max(n, other):.2f}")
            continue
        words = "right on" if abs(off) <= close else f"{abs(off):.2f} s {'late' if off > 0 else 'early'} for"
        lines.append(f"{t:7.2f}  {what} is {words} the {name} at {n:.2f}" + (f" ({frames:.0f} frames)" if words != "right on" else ""))
    if len(lines) > 60:
        lines = lines[:60] + [f"...and {len(lines) - 60} more"]
    return lines


def _moments(s: Scan) -> list[tuple[float, float, str]]:
    found = [(p + 1, a, b, "burst of movement") for a, b, p in s.bursts()]
    found += [(p + 5, a, b, "something moves fast while the camera is calm") for a, b, p in s.bursts(calm=True)]
    found += [(9.0, t, t + d, "flash") for t, d in s.flashes]
    found += [(3.0, a, b, "quick cuts") for a, b in zip(s.cuts, s.cuts[1:]) if b - a < 0.6]
    out: list[tuple[float, float, str]] = []
    for _, a, b, why in sorted(found, reverse=True):
        a, b = max(s.start, a - 0.4), min(s.end, b + 0.4, a + 8)
        if len(out) < 6 and all(b < p or a > q for p, q, _ in out):
            out.append((a, b, why))
    return sorted(out)


def skim(source: str) -> Result:
    m = media.open_source(source)
    s, snd, talk = _whole(m)
    aspect = m.width / m.height
    limit = min(3, max(1, math.ceil(m.duration / 60))) * sheet.per_sheet(aspect, False)
    width = sheet.cell_width(aspect, False)

    # One frame from every shot first, then fill the widest gaps.
    edges = [0.0, *s.cuts, m.duration]
    want = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    if len(want) > limit:
        want = [want[i] for i in np.linspace(0, len(want) - 1, limit).astype(int)]
    marks = sorted({0.0, *want, max(0.0, m.duration - 0.1)})
    while len(marks) < limit:
        gap, i = max((b - a, i) for i, (a, b) in enumerate(zip(marks, marks[1:])))
        if gap < 0.25:
            break
        marks.insert(i + 1, (marks[i] + marks[i + 1]) / 2)
    cells = [Cell(t, f) for t, f in _grab(m, marks[:limit], width)]
    each = sheet.per_sheet(aspect, False)
    images = [sheet.sheet(cells[i:i + each]) for i in range(0, len(cells), each)]
    closer = _moments(s)
    images.append(_strip(m, s, snd, talk, [(a, b) for a, b, _ in closer]))

    out = [f"SKIM of {m.title}: {m.duration:.2f} s, {m.width}x{m.height}, {m.fps:.3g} frames/s, "
           + ("with sound" if m.has_audio else "no sound track"),
           "Pictures: overview frames, then a strip of movement and sound over time (shaded = worth a closer watch).",
           "Speeds are picture widths a second. Camera directions are where the camera turns, not where the picture slides.",
           "", "MOVEMENT", *_phases(s)]
    if s.cuts:
        shown = ", ".join(f"{c:.2f}" for c in s.cuts[:120])
        out += ["", f"CUTS ({len(s.cuts)}): {shown}" + (" ..." if len(s.cuts) > 120 else "")]
    if s.flashes:
        out.append("FLASHES: " + ", ".join(f"{t:.2f} ({d * 1000:.0f} ms)" for t, d in s.flashes[:40])
                   + "  (a flash, a burst of light, or a very quick cutaway)")
    if s.fades:
        out.append("FADES: " + ", ".join(f"{t:.2f} {w}" for t, w in s.fades[:40]))
    if m.has_audio:
        out += ["", "SOUND", *_sound_lines(snd)]
        sync = _sync(s, snd, m.fps)
        if sync:
            out += ["CUTS AGAINST THE SOUND", *sync]
        if talk:
            out += ["", "SPEECH (automatic, may mishear)", *_talk_lines(talk, 14_000)]
    if closer:
        out += ["", "WORTH A CLOSER WATCH (picked by movement; add any your question needs)"]
        out += [f"watch({a:.2f}, {b:.2f})  {why}, about {_estimate(m, a, b):,} tokens" for a, b, why in closer]
    gap = 1 / s.fps
    out += ["", "What this pass covered", *_file_trouble(s, m),
            f"- Cuts and flashes: checked {s.fps:.3g} times a second across {f'the part up to {s.seen_to:.2f} s' if s.seen_to < s.end - 0.5 else 'the whole video'}{', but see TOO FAST above' if s.busy else ''}. Movement: about 10 times a second.",
            f"- Seen as pictures: {len(cells)} frames. Everything between them is measured, not seen.",
            f"- It could have missed: anything shorter than {gap:.2f} s, slow drifts, small or low-contrast movement, "
            "soft dissolves, flash and whip-pan transitions (not listed as cuts), jump cuts within one shot, and what an event means. Watch closely before stating details."]
    return _finish("\n".join(out), images)


def _sound_lines(snd: sound.Sound, a: float = 0.0, b: float = math.inf) -> list[str]:
    out = []
    beats = [t for t in snd.beats if a <= t <= b]
    other = "" if not snd.bpm or 95 <= snd.bpm <= 145 else (
        f" (or {snd.bpm / 2:.0f}, counted at half speed)" if snd.bpm > 145 else f" (or {snd.bpm * 2:.0f}, counted at double speed)")
    out.append(f"Beat: about {snd.bpm:.0f} a minute{other}, from {beats[0]:.2f} to {beats[-1]:.2f}" if beats and snd.bpm else "No steady beat found")
    if beats and not snd.sure:
        out.append("The tempo is measured, but which hits are ON the beat is a guess, so cuts are compared with the hits instead")
    hits = sorted(sorted((h for h in snd.hits if a <= h[0] <= b), key=lambda h: -h[1])[:24])
    if hits:
        out.append("Strongest hits: " + ", ".join(f"{t:.2f}" for t, _ in hits))
    changes = [c for c in snd.changes if a <= c <= b]
    if changes:
        out.append("Sound changes character around: " + ", ".join(f"{c:.1f}" for c in changes))
    quiet = [(p, q) for p, q in snd.silences if q > a and p < b]
    if quiet:
        out.append("Silent: " + ", ".join(f"{p:.2f}-{q:.2f}" for p, q in quiet[:20]) + (f" and {len(quiet) - 20} more" if len(quiet) > 20 else ""))
    return out


def _talk_lines(talk, limit: int) -> list[str]:
    out, used = [], 0
    for a, b, words in talk:
        line = f"{a:7.2f}-{b:.2f}  {words}"
        used += len(line)
        if used > limit:
            out.append(f"...speech goes on after {a:.0f} s; listen(start, end) gives the rest")
            break
        out.append(line)
    return out


# ---- watch ---------------------------------------------------------------------------------------

def _close(m: Media, a: float, b: float, crop) -> Scan:
    fps = min(m.fps, 60.0 if b - a <= 4 else 30.0)
    return _remember(("close", m.key, round(a, 3), round(b, 3), crop), lambda: motion.scan(m, a, b, fps, 1, crop))


def _pick(s: Scan, fps: float) -> list[float]:
    """Frame times. An even rate if it fits, otherwise closer together where more moves."""
    grid = np.arange(round((s.end - s.start) * s.fps)) / s.fps + s.start
    if not len(grid):
        return [s.start]
    if fps or (s.end - s.start) * min(s.fps, 12) <= MAX_FRAMES:
        rate = min(fps or max(12.0, min(s.fps, 24 / max(s.end - s.start, 0.1))), s.fps)
        times = set(np.round(np.arange(math.ceil((s.end - s.start) * rate - 1e-6)) / rate * s.fps) / s.fps + s.start)
        return sorted(times if fps else times | _edits(s, grid))[:MAX_FRAMES]
    e = np.interp(grid, [x.t for x in s.steps], [x.energy for x in s.steps]) if s.steps else np.zeros(len(grid))
    e = np.convolve(np.pad(e, 4, mode="edge"), np.ones(9) / 9, "valid")
    weight = np.cumsum(0.25 * max(e.mean(), 0.02) + np.minimum(e, 6 * max(np.median(e), 0.05) + e.mean()))
    room = MAX_FRAMES - min(16, 2 * (len(s.cuts) + len(s.flashes)))
    idx = np.searchsorted(weight, np.linspace(0, weight[-1], room, endpoint=False), side="right")
    return sorted(set(grid[np.clip(idx, 0, len(grid) - 1)]) | _edits(s, grid))[:MAX_FRAMES]


def _edits(s: Scan, grid: np.ndarray) -> set[float]:
    """The last frame before and the first frame after each edit, so it can be seen and not only listed."""
    out = set()
    for c in (s.cuts + [t for t, _ in s.flashes] + [p[0] for p in s.pops()])[:8]:
        i = int(np.clip(round((c - s.start) * s.fps), 1, len(grid) - 1))
        out |= {grid[i - 1], grid[i]}
    return out


def pick_times(source: str, start: float, end: float) -> list[float]:
    m = media.open_source(source)
    return _pick(_close(m, *_span(m, start, end), None), 0)


def _estimate(m: Media, a: float, b: float) -> int:
    aspect = m.width / m.height
    n = min(MAX_FRAMES, max(24, math.ceil((b - a) * 12)))
    w = sheet.cell_width(aspect)
    rows = math.ceil(n / (sheet.WIDE // w))
    return round((picture_tokens(sheet.WIDE, rows * round(w / aspect + sheet.BAR)) + 500 + 1400) / 100) * 100


def watch(source: str, start: float, end: float, fps: float = 0.0, region: str = "", arrows: bool = True) -> Result:
    m = media.open_source(source)
    a, b = _span(m, start, end)
    crop = _region(region)
    s = _close(m, a, b, crop)
    snd = _remember(("sound", m.key), lambda: sound.analyse(media.audio(m)))
    whole = _memory.get(("whole", m.key))
    talk = whole[2] if whole else _remember(("talk", m.key, a, b), lambda: sound.speech(m, a, b))
    talk = [p for p in talk if p[1] > a and p[0] < b]
    followed = motion.tracks(s.steps, s.cuts)
    things, spots = followed[:3], motion.in_place(s.steps, followed)
    paths, stops, speeds = [tr.path for tr in things], [tr.stops() for tr in things], [tr.speeds for tr in things]
    times = _pick(s, fps)

    aspect = (m.width * crop[2]) / (m.height * crop[3]) if crop else m.width / m.height
    wanted = {round((t - a) * s.fps) for t in times}
    cells = [Cell(t, f) for i, (t, f) in enumerate(media.frames(m, s.fps, a, b, sheet.cell_width(aspect), crop)) if i in wanted]
    if not cells:
        raise VideoError("No picture could be decoded for that stretch.")

    hits = [(t, v) for t, v in snd.hits if a <= t <= b]
    events: list[tuple[float, str, str, tuple]] = [(t, "CUT", "to a new shot, or a sudden jump", CUT) for t in s.cuts]
    events += [(t, "FLASH", f"or burst of light, or a very quick cutaway, about {d * 1000:.0f} ms", INK) for t, d in s.flashes]
    events += [(t, "FADE", w, INK) for t, w in s.fades]
    pops = s.pops(followed)
    if len(pops) <= 30:
        events += [(t, "CHANGE", f"something appears, vanishes or changes at ({x:.2f},{y:.2f}), {_place(x, y)}", INK) for t, x, y, _ in pops]
    for i, tr in enumerate(things):
        events += [(t, "TURN", f"thing {NAMES[i]} reverses, {w}", sheet.TRAIL[i]) for t, w in tr.turns()]
        events += [(t, "STOP", f"thing {NAMES[i]} comes to rest", sheet.TRAIL[i]) for t, _ in stops[i]]
        events += [(t, "GO", f"thing {NAMES[i]} sets off again", sheet.TRAIL[i]) for _, t in stops[i]]
    for t, _ in sorted(hits, key=lambda h: -h[1])[:20]:
        events.append((t, "sound hit", "on the beat" if snd.sure and any(abs(t - x) < 0.04 for x in snd.beats) else "", BEAT))
    events.sort()

    before = [a - 1] + [c.t for c in cells]
    rows = []
    for c, last in zip(cells, before):
        near = min(s.steps, key=lambda x: abs(x.t - c.t), default=None)
        c.notes = [(kind if kind != "sound hit" else "hit", colour) for t, kind, _, colour in events if last + 0.004 < t <= c.t + 0.004]
        cam = _camera(near.pan, near.tilt, near.zoom, near.roll) if near and abs(near.t - c.t) < 0.1 else "unclear"
        if near and not near.camera_known:
            cam = "unclear"
        if cam not in ("still", "unclear"):
            c.notes.append((f"cam {cam}", CAMERA))
        seen = []
        for i, tr in enumerate(things):
            if any(t0 + 0.02 < c.t < t1 - 0.02 for t0, t1 in stops[i]):
                x, y = next((x, y) for t, x, y in reversed(paths[i]) if t <= c.t)
                seen.append(f"{NAMES[i]} resting at ({x:.2f},{y:.2f})")
                continue
            path = [(t, x, y) for t, x, y in paths[i] if c.t - 0.35 <= t <= c.t + 0.02]
            if not path or c.t - path[-1][0] > 0.12:
                continue
            if arrows:
                c.trails.append((i, [(x, y) for _, x, y in path]))
            t1, x1, y1 = path[-1]
            vx, vy = speeds[i][next(k for k, q in enumerate(paths[i]) if q[0] == t1)]
            v = vx, vy / aspect
            speed = math.hypot(*v)
            seen.append(f"{NAMES[i]} at ({x1:.2f},{y1:.2f}) " + (f"{_way(*v)} {speed:.2f}" if speed > STILL else "holding"))
        rows.append(f"{c.t:7.3f}  camera {cam}" + (" | " + " | ".join(seen) if seen else ""))

    each = sheet.per_sheet(aspect)
    images = [sheet.sheet(cells[i:i + each]) for i in range(0, len(cells), each)]
    images.append(_strip(m, s, snd, talk))

    gaps = np.diff([c.t for c in cells]) if len(cells) > 1 else np.array([0.0])
    out = [f"WATCH {a:.2f}-{b:.2f} s of {m.title}" + (f", zoomed into {region} (positions and speeds are within that part)" if crop else "")
           + ("" if m.has_audio else ", no sound track"),
           "Read the frames left to right, top to bottom. A coloured trail is where a moving thing has been over the last third of a second; "
           "its arrowhead is where it is now. Speeds are picture widths a second. Camera directions are where the camera turns.",
           "", "EVENTS IN ORDER", *([f"{t:7.3f}  {kind}  {w}".rstrip() for t, kind, w, _ in events] or ["none measured"])]
    known = [x for x in s.steps if x.camera_known]
    pan, tilt = (np.mean([getattr(x, n) for x in known]) if known else 0.0 for n in ("pan", "tilt"))
    panning = math.hypot(pan, tilt) > STILL
    if len(known) > 0.7 * len(s.steps) and STILL >= math.hypot(pan, tilt) > 0.008 and math.hypot(pan, tilt) * (b - a) > 0.02:
        out += ["", f"CAMERA: a slow drift {_way(pan, tilt)}, about {math.hypot(pan, tilt):.3f} a second. Shown as still below because it is so slow."]
    if spots:
        out += ["", "MOVING IN PLACE (spinning, shaking, flickering, waving or fading: the pictures show which, and which way)",
                *[f"at ({x:.2f},{y:.2f}), {_place(x, y)}, {t0:.2f}-{t1:.2f} s" for t0, t1, x, y in spots]]
    if fixed := motion.held(s.steps, followed):
        out += ["", "HOLDS ITS PLACE ON SCREEN WHILE THE VIEW MOVES (graphics laid over the video, or something the camera follows: "
                "the pictures show which)", *[f"at ({x:.2f},{y:.2f}), {_place(x, y)}, {t0:.2f}-{t1:.2f} s" for t0, t1, x, y in fixed]]
    if things:
        out += ["", "THINGS THAT MOVE"]
        for i, tr in enumerate(things):
            vx, vy = np.mean(tr.scene, axis=0)
            through = (f"; through the scene, camera taken out, it travels {_way(vx, vy)} {math.hypot(vx, vy):.2f}"
                       if math.hypot(vx, vy) > STILL else "; it stands still in the scene") if panning else ""
            out.append(f"{NAMES[i]} ({('orange', 'blue', 'pink')[i]}): on screen {_story(tr, aspect)}{through}")
    elif s.steps and np.mean([len(x.blobs) > 0 for x in s.steps]) > 0.5:
        out += ["", "THINGS THAT MOVE: plenty moves here, but it is too tangled to follow one thing by measurement. Go by the pictures."]
    elif panning and not spots:
        out += ["", "THINGS THAT MOVE: nothing measured moving across the picture by itself. Whatever slides across the picture here is standing still in the scene "
                "while the camera moves."]
    out += ["", "FRAME BY FRAME", *rows]
    if m.has_audio:
        out += ["", "SOUND", *_sound_lines(snd, a, b)]
        out += _sync(s, snd, m.fps)
        if talk:
            out += ["SPEECH (automatic, may mishear)", *_talk_lines(talk, 5000)]
    unknown = np.mean([not x.camera_known for x in s.steps]) if s.steps else 0
    out += ["", "What this pass covered",
            f"- Seen: {len(cells)} frames, {gaps.min():.3f} to {gaps.max():.3f} s apart. Measured: movement {s.fps:.3g} times a second"
            + (f" (the file has {m.fps:.3g})." if m.fps > s.fps + 0.5 else ", every frame in the file."),
            "- It could have missed: things that barely move or blend into the background, more than three movers at once, "
            "and which trail belongs to what when things cross. If the numbers and the pictures disagree, trust neither yet: look closer."]
    out += _file_trouble(s, m)
    if len(cells) >= MAX_FRAMES and cells[-1].t < min(b, s.seen_to) - 2.5 * max(gaps.max(), 1 / s.fps):
        out.append(f"- STOPPED EARLY at {cells[-1].t:.2f} s: that rate only fits {MAX_FRAMES} frames. Call again from there for the rest.")
    if unknown > 0.3:
        out.append(f"- Camera movement was unclear for {unknown:.0%} of this stretch (plain background, or too much changing at once). Judge it from the pictures.")
    return _finish("\n".join(out), images)


def _story(tr: motion.Track, aspect: float) -> str:
    p, stops = tr.path, tr.stops()
    (t0, x0, y0), (t1, x1, y1) = p[0], p[-1]
    dist = [math.hypot(b[1] - a[1], (b[2] - a[2]) / aspect) for a, b in zip(p, p[1:])]
    rate = [d / (b[0] - a[0]) for d, a, b in zip(dist, p, p[1:]) if (a[0], b[0]) not in stops]
    if len(rate) >= 6:  # it starts and stops part way through a frame
        rate = rate[1:-1]
    n = max(1, len(rate) // 5)
    mid = max(0, len(rate) // 2 - n // 2)
    first, middle, last = (float(np.median(k)) for k in (rate[:n], rate[mid:mid + n], rate[-n:]))
    turns = tr.turns()
    net = math.hypot(x1 - x0, (y1 - y0) / aspect)
    way = f"moves {_way(x1 - x0, (y1 - y0) / aspect)}" if net > 0.35 * sum(dist) else "moves around"
    more = lambda q, r: q > 1.4 * r + 0.02  # noqa: E731
    numbers = f"{first:.2f} then {last:.2f}"
    if len(turns) > 1:
        change, numbers = "speed keeps changing", f"{min(rate):.2f} to {max(rate):.2f}"
    elif not turns and more(middle, max(first, last)):
        change, numbers = "speeds up then slows down", f"{first:.2f}, {middle:.2f}, {last:.2f}"
    elif not turns and more(min(first, last), middle):
        change, numbers = "slows down then speeds up", f"{first:.2f}, {middle:.2f}, {last:.2f}"
    else:
        change = "speeds up" if more(last, first) else "slows down" if more(first, last) else "steady speed"
    out = f"{t0:.2f}-{t1:.2f} s, from ({x0:.2f},{y0:.2f}) to ({x1:.2f},{y1:.2f}), {way}, {change} ({numbers})"
    if stops:
        out += "; " + ", ".join(f"rests {u:.2f}-{v:.2f}" for u, v in stops)
    if turns:
        kinds = sorted({w for _, w in turns})
        out += "; turns: " + ", ".join(f"{sum(w == k for _, w in turns)}x {k}" for k in kinds)
    return out


# ---- look and listen -----------------------------------------------------------------------------

def look(source: str, time: float, region: str = "", count: int = 1) -> Result:
    m = media.open_source(source)
    if not 0 <= time <= m.duration:
        raise VideoError(f"The video runs from 0 to {m.duration:.2f} s, so there is no {time:g} s.")
    crop = _region(region)
    count = int(np.clip(count, 1, 6))
    aspect = (m.width * crop[2]) / (m.height * crop[3]) if crop else m.width / m.height
    cols = 1 if count == 1 else 2 if aspect > 1 else min(count, 3)
    width = int(min(sheet.WIDE / cols, sheet.TALL * aspect))
    first = min(time, max(0.0, m.duration - count / m.fps - 0.02))
    cells = [Cell(t, f) for t, f in media.frames(m, m.fps, first, first + (count + 0.5) / m.fps, width, crop)][:count]
    if not cells:
        raise VideoError("No picture could be decoded at that moment.")
    return _finish(f"LOOK at {cells[0].t:.3f} s of {m.title}" + (f", zoomed into {region}" if crop else "")
                   + (f": {len(cells)} neighbouring frames, {1 / m.fps:.3f} s apart" if len(cells) > 1 else "")
                   + ". A still: use watch for anything about movement.", [sheet.sheet(cells)])


def listen(source: str, start: float, end: float) -> Result:
    m = media.open_source(source)
    a, b = _span(m, start, end)
    if not m.has_audio:
        return Result(f"{m.title} has no sound track, so there is nothing to listen to.")
    import librosa

    y = media.audio(m, a, b)
    snd = sound.analyse(y, a)
    talk = sound.speech(m, a, b)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=media.SR, n_mels=96, hop_length=max(256, len(y) // 1400)), ref=np.max, top_db=70)
    lanes = sheet.strip(
        a, b, [Lane("loudness", snd.level_t, (snd.level + 50) / 50, SOUND)],
        {"beats": snd.beats, "hits": [t for t, _ in sorted(snd.hits, key=lambda h: -h[1])[:150]]}, [(p, q) for p, q, _ in talk])
    out = [f"LISTEN {a:.2f}-{b:.2f} s of {m.title}", "The picture shows the sound: bright = loud, low notes at the bottom.",
           *_sound_lines(snd), *(["SPEECH (automatic, may mishear)", *_talk_lines(talk, 30_000)] if talk else ["No speech found"]),
           "", "This is measured sound, not hearing: it cannot tell you the mood, the instrument or whether a voice sounds upset."]
    return _finish("\n".join(out), [sheet.spectrum((mel + 70) / 70, lanes)])
