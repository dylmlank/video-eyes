"""Draws the pictures Claude reads: motion sheets, big frames, the timeline strip and the sound view."""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDE = 1540      # sheet width: 55 patches of 28 px, so nothing is wasted or shrunk
TALL = 1260
BAR = 24
INK, PAPER, FAINT = (235, 235, 235), (18, 18, 20), (70, 70, 76)
TRAIL = [(255, 140, 0), (0, 210, 255), (255, 80, 200)]  # thing A, B, C
CAMERA, THING, SOUND, BEAT, CUT, TALK = (90, 200, 120), TRAIL[0], (150, 150, 235), (255, 225, 90), (255, 70, 70), (90, 150, 200)


def _font(size: int):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


SMALL, TINY = _font(16), _font(13)


@dataclass
class Cell:
    t: float
    picture: np.ndarray
    notes: list[tuple[str, tuple]] = field(default_factory=list)
    trails: list[tuple[int, list[tuple[float, float]]]] = field(default_factory=list)  # (thing, path in fractions)


def jpeg(img: Image.Image, quality: int = 78) -> bytes:
    out = io.BytesIO()
    img.save(out, "JPEG", quality=quality, optimize=True)
    return out.getvalue()


def cell_width(aspect: float, big: bool = True) -> int:
    """Cells of equal area whatever the shape, in a whole number of columns."""
    cols = max(1, round(WIDE / math.sqrt((84_000 if big else 37_000) * aspect)))
    return WIDE // cols


def per_sheet(aspect: float, big: bool = True) -> int:
    w = cell_width(aspect, big)
    return (WIDE // w) * max(1, TALL // (round(w / aspect) + BAR))


def sheet(cells: list[Cell]) -> Image.Image:
    h, w = cells[0].picture.shape[:2]
    cols = max(1, WIDE // w)
    rows = math.ceil(len(cells) / cols)
    img = Image.new("RGB", (cols * w, rows * (h + BAR)), PAPER)
    d = ImageDraw.Draw(img)
    for i, c in enumerate(cells):
        x, y = i % cols * w, i // cols * (h + BAR)
        img.paste(Image.fromarray(cv2.cvtColor(c.picture, cv2.COLOR_BGR2RGB)), (x, y + BAR))
        d.text((x + 5, y + 3), f"{c.t:.2f}s", INK, SMALL)
        nx = x + 78
        for text, colour in c.notes:
            size = d.textlength(text, TINY)
            if nx + size > x + w - 4:
                break
            d.text((nx, y + 5), text, colour, TINY)
            nx += size + 9
        for thing, path in c.trails:
            _trail(d, [(x + px * w, y + BAR + py * h) for px, py in path], TRAIL[thing % 3])
        d.rectangle((x, y, x + w - 1, y + h + BAR - 1), outline=FAINT)
    return img


def _trail(d: ImageDraw.ImageDraw, path, colour) -> None:
    if len(path) < 2 or math.dist(path[0], path[-1]) < 3 and max(math.dist(path[0], p) for p in path) < 3:
        return
    d.line(path, (0, 0, 0), 5, joint="curve")
    d.line(path, colour, 3, joint="curve")
    (x0, y0), (x1, y1) = path[-2], path[-1]
    if (x0, y0) != (x1, y1):
        a = math.atan2(y1 - y0, x1 - x0)
        d.polygon([(x1 + 6 * math.cos(a), y1 + 6 * math.sin(a))]
                  + [(x1 + 9 * math.cos(a + k), y1 + 9 * math.sin(a + k)) for k in (2.5, -2.5)], colour, (0, 0, 0))


@dataclass
class Lane:
    name: str
    t: np.ndarray
    v: np.ndarray   # 0 to 1
    colour: tuple


def strip(start: float, end: float, lanes: list[Lane], marks: dict[str, list[float]], talk=(), closer=()) -> Image.Image:
    """Movement and sound against one time axis. marks: cuts, flashes, beats, hits."""
    left, lane_h, gap = 92, 46, 8
    img = Image.new("RGB", (WIDE, 34 + len(lanes) * (lane_h + gap) + 44), PAPER)
    d = ImageDraw.Draw(img)
    bottom = img.height - 22
    X = lambda t: left + (t - start) / max(end - start, 1e-6) * (WIDE - left - 14)  # noqa: E731
    for a, b in closer:
        d.rectangle((X(a), 24, max(X(b), X(a) + 3), bottom), fill=(44, 40, 30))
    step = next((s for s in (.1, .2, .5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800) if (end - start) / s <= 16), 3600)
    for k in range(math.ceil(start / step - 1e-6), int(end / step + 1e-6) + 1):
        d.line((X(k * step), 24, X(k * step), bottom), (44, 44, 48))
        d.text((X(k * step) + 2, bottom + 3), f"{k * step:g}s", INK, TINY)
    if len(marks.get("beats", [])) < 260:
        for t in marks.get("beats", []):
            d.line((X(t), 24, X(t), bottom), (92, 84, 40))
    y = 30
    for lane in lanes:
        d.text((4, y + lane_h // 2 - 7), lane.name, lane.colour, TINY)
        base = y + lane_h
        d.line((left, base, WIDE - 14, base), FAINT)
        if len(lane.t):
            col = np.clip(((lane.t - start) / max(end - start, 1e-6) * (WIDE - left - 14)).astype(int), 0, WIDE - left - 15)
            tops = np.zeros(WIDE - left - 14)
            np.maximum.at(tops, col, np.clip(lane.v, 0, 1))
            seen = np.zeros(len(tops), bool)
            seen[col] = True
            tops = np.interp(np.arange(len(tops)), np.flatnonzero(seen), tops[seen])
            for i, v in enumerate(tops):
                if v > 0.01:
                    d.line((left + i, base - v * lane_h, left + i, base), lane.colour)
        y += lane_h + gap
    for t in marks.get("hits", []):
        d.polygon([(X(t), y + 2), (X(t) - 4, y + 10), (X(t) + 4, y + 10)], BEAT)
    d.text((4, y), "hits / talk", BEAT, TINY)
    for a, b in talk:
        d.rectangle((X(a), y + 12, max(X(b), X(a) + 2), y + 17), fill=TALK)
    for name, colour in (("cuts", CUT), ("flashes", (255, 255, 255))):
        for t in marks.get(name, []):
            d.line((X(t), 18, X(t), bottom), colour, 2)
    d.text((left, 2), "red line = cut   white line = flash   faint yellow line = beat   triangle = sound hit", INK, TINY)
    return img


def spectrum(img: np.ndarray, below: Image.Image) -> Image.Image:
    """A picture of the sound (low notes at the bottom), sharing its time axis with the strip below it."""
    left, h = 92, 220
    out = Image.new("RGB", (WIDE, h + below.height), PAPER)
    colours = cv2.applyColorMap((np.clip(img[::-1], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    out.paste(Image.fromarray(cv2.cvtColor(cv2.resize(colours, (WIDE - left - 14, h)), cv2.COLOR_BGR2RGB)), (left, 0))
    d = ImageDraw.Draw(out)
    d.text((4, 4), "high notes", INK, TINY)
    d.text((4, h - 18), "low notes", INK, TINY)
    out.paste(below, (0, h))
    return out
