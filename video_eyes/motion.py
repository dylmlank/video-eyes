"""Measures movement between neighbouring frames, and separates the camera from what moves in front of it.

Units: positions are fractions of the picture (0-1, top left is 0,0). Speeds are picture widths a second.
pan and tilt describe the camera: pan > 0 is the camera turning right, so the scene slides left on screen.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import islice

import cv2
import numpy as np

from .media import Media, VideoError, frames

WIDTH = 320
WORKERS = 6


@dataclass
class Blob:
    x: float
    y: float
    w: float
    h: float
    vx: float
    vy: float
    area: float
    sx: float = 0.0  # speed across the screen, where vx, vy is speed through the scene with the camera taken out
    sy: float = 0.0

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))

    @property
    def holds(self) -> bool:
        """It only seems to move because the view slides behind it: on screen it stays put."""
        return self.speed > 0.03 and float(np.hypot(self.sx, self.sy)) < 0.25 * self.speed


@dataclass
class Step:
    """Movement from time t to t + dt."""
    t: float
    dt: float
    pan: float
    tilt: float
    zoom: float      # growth a second: 0.3 means the picture grows 30% a second
    roll: float      # degrees a second
    camera_known: bool
    blobs: list[Blob]
    shape: float = 1.0  # picture width / height, turns a speed in widths into a share of the height
    movers: int = 0     # separate moving patches seen, including ones too many to list
    pops: list[tuple[float, float, float]] = field(default_factory=list)  # changes in place: x, y, area
    repeat: bool = False  # the same picture twice, so nothing to measure
    held: list[tuple[float, float, float, float]] = field(default_factory=list)  # fixed on screen while the view moves: x, y, w, h

    @property
    def subject(self) -> Blob | None:
        return self.blobs[0] if self.blobs else None

    @property
    def camera_speed(self) -> float:
        return float(np.hypot(self.pan, self.tilt)) + abs(self.zoom) * 0.5 + abs(self.roll) / 180

    @property
    def energy(self) -> float:
        return self.camera_speed + sum(b.speed * min(1.0, 4 * b.area ** 0.5) for b in self.blobs)


def _points(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where points of a are found again in b. Taken evenly from every part of the picture, because the crisp corners
    of a scoreboard or caption would otherwise crowd out a softer background."""
    h, w = a.shape
    sharp = cv2.cornerMinEigenVal(a, 3)
    found = []
    for y0, y1 in zip(range(0, h, -(-h // 6)), [*range(-(-h // 6), h, -(-h // 6)), h]):
        for x0, x1 in zip(range(0, w, -(-w // 8)), [*range(-(-w // 8), w, -(-w // 8)), w]):
            best = float(sharp[y0:y1, x0:x1].max())
            if best < 1e-4:  # plain wall or sky
                continue
            p = cv2.goodFeaturesToTrack(a[y0:y1, x0:x1], 6, max(0.05, min(5e-5 / best, 0.99)), 6)
            if p is not None:
                found.append(p + np.float32([x0, y0]))
    if not found:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    p = np.concatenate(found)
    lk = dict(winSize=(17, 17), maxLevel=4)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **lk)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
    good = (ok & ok2).ravel().astype(bool) & (np.abs(back - p).reshape(-1, 2).max(1) < 1)
    return p[good].reshape(-1, 2), q[good].reshape(-1, 2)


def _cells(p: np.ndarray, shape: tuple[int, int], across: int, down: int) -> set:
    return {(int(x * across / shape[1]), int(y * down / shape[0])) for x, y in p}


def _fit(p: np.ndarray, q: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray | None, np.ndarray]:
    """2x3 matrix most of the points follow, and the points that do. None if they do not agree across the picture,
    otherwise one object on a plain wall reads as a camera move."""
    if len(p) >= 10:
        m, inliers = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if m is not None:
            pts = p[inliers.ravel().astype(bool)]
            if len(_cells(pts, shape, 4, 3)) >= 5 and len(pts) >= 0.3 * len(p):
                return m, pts
    return None, p[:0]


def _soft_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float] | None:
    """How far a picture without sharp points, such as clouds or a blurred wall, slid: every pixel's slope has a say.
    None unless most of the picture has slopes to go by and agrees. Only good for less than a pixel or two."""
    h, w = a.shape
    fa, fb = (cv2.GaussianBlur(i, (0, 0), 2).astype(np.float32) for i in (a, b))
    mid = (fa + fb) / 2
    gx, gy, gt = cv2.Sobel(mid, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(mid, cv2.CV_32F, 0, 1) / 8, fb - fa
    cell = lambda i: cv2.resize(i, (4, 3), interpolation=cv2.INTER_AREA).ravel()  # noqa: E731
    xx, yy, xy, xt, yt = (cell(p * q) for p, q in ((gx, gx), (gy, gy), (gx, gy), (gx, gt), (gy, gt)))
    det = xx * yy - xy * xy
    good = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2) > 0.02
    if good.sum() < 7:
        return None
    each = np.stack([(xy * yt - yy * xt)[good] / det[good], (xy * xt - xx * yt)[good] / det[good]], axis=1)
    d = np.median(each, axis=0)
    agree = np.hypot(*(each - d).T) < 0.1 + 0.3 * np.hypot(*d)
    return (float(d[0]), float(d[1])) if agree.mean() > 0.6 and np.hypot(*d) < 2 else None


def _camera(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, bool]:
    """2x3 matrix carrying the background of a onto b, and whether that could be measured."""
    h, w = a.shape
    still = np.float64([[1, 0, 0], [0, 1, 0]])
    p, q = _points(a, b)
    diff = cv2.absdiff(a, b)
    changed = cv2.dilate((cv2.GaussianBlur(diff, (5, 5), 0) > 2).astype(np.uint8), np.ones((5, 5), np.uint8))

    def left(m: np.ndarray, where: np.ndarray | None = None) -> float:
        """Share of the difference that remains once a is moved by m."""
        moved = cv2.absdiff(cv2.warpAffine(a, m, (w, h), borderMode=cv2.BORDER_REPLICATE), b)
        return cv2.mean(np.minimum(moved, 40), where)[0] / max(cv2.mean(np.minimum(diff, 40), where)[0], 1e-6)

    everything, _ = _fit(p, q, a.shape)
    # Graphics laid over the video stay put while the view behind them moves, so also ask only the points that moved.
    moving = np.hypot(*(q - p).T) > 0.12
    behind, pts = _fit(p[moving], q[moving], a.shape)
    if behind is not None and len(_cells(pts, a.shape, 8, 6)) < 0.4 * len(_cells(p, a.shape, 8, 6)):
        behind = None  # too little of the picture: that is a big thing moving, not the view
    # A real camera move lines the pictures up better than doing nothing. A fading scoreboard only drags the points about.
    # On real footage true moves leave at most 0.94 of the difference and false ones at least 0.99.
    choices = [m for m, where in ((everything, None), (behind, changed)) if m is not None and left(m, where) < 0.95]
    if choices:
        return min(choices, key=lambda m: left(m, changed) * (1 if m is everything else 1.1)), True
    if everything is None and (soft := _soft_shift(a, b)) is not None:
        return (still if np.hypot(*soft) < 0.08 else np.float64([[1, 0, soft[0]], [0, 1, soft[1]]])), True
    # No move found. That is only a still camera if the detailed parts of the picture stayed as they were.
    grid = lambda i: cv2.resize(i, (16, 9), interpolation=cv2.INTER_AREA)  # noqa: E731
    detail = grid(cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)) > 4
    differs = grid(cv2.GaussianBlur(diff, (5, 5), 0).astype(np.float32)) > 1.5
    return still, everything is not None and (differs & detail).sum() < 0.25 * max(detail.sum(), 1)


def _shift(a: np.ndarray, b: np.ndarray, ca: np.ndarray, cb: np.ndarray, region: np.ndarray) -> tuple[float, float, float]:
    """How far the thing inside region moved from a to b, in pixels, and how well that explains the change (0-1).
    a and b are grey, for a quick search; ca and cb are the same frames in colour, to check the answer.

    Tries every shift. A pixel supports a shift if it matches where it came from or where it went,
    so background that was covered or uncovered does not vote against the right answer.
    """
    h, w = a.shape

    def best(a, b, region, centre, reach, points):
        ys, xs = np.nonzero(region)
        pick = np.linspace(0, len(xs) - 1, min(len(xs), points)).astype(int)
        ys, xs = ys[pick], xs[pick]
        dy, dx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
        dx, dy = (dx + centre[0]).ravel()[:, None], (dy + centre[1]).ravel()[:, None]
        hh, ww = a.shape
        came = np.abs(b[ys, xs] - a[np.clip(ys - dy, 0, hh - 1), np.clip(xs - dx, 0, ww - 1)])
        went = np.abs(a[ys, xs] - b[np.clip(ys + dy, 0, hh - 1), np.clip(xs + dx, 0, ww - 1)])
        cost = np.minimum(np.minimum(came, went), 60).mean(1) + 0.02 * np.hypot(dx, dy)[:, 0]
        i = int(cost.argmin())
        return int(dx[i, 0]), int(dy[i, 0]), cost.reshape(2 * reach + 1, -1), divmod(i, 2 * reach + 1)

    half = tuple(cv2.resize(i, (w // 2, h // 2), interpolation=cv2.INTER_AREA).astype(np.float32) for i in (a, b))
    small = cv2.resize(region, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    cx, cy = (0, 0) if not small.any() else best(*half, small, (0, 0), 22, 110)[:2]
    dx, dy, cost, (r, c) = best(a.astype(np.float32), b.astype(np.float32), region, (2 * cx, 2 * cy), 3, 260)

    def between(lo, mid, hi):  # fraction of a pixel, from the curve through three costs
        bend = lo - 2 * mid + hi
        return 0.0 if bend <= 1e-6 else float(np.clip(0.5 * (lo - hi) / bend, -0.5, 0.5))
    fx = between(cost[r, c - 1], cost[r, c], cost[r, c + 1]) if 0 < c < 6 else 0.0
    fy = between(cost[r - 1, c], cost[r, c], cost[r + 1, c]) if 0 < r < 6 else 0.0
    # Real movement shows up twice: the thing came from somewhere in a, and what was there went somewhere in b.
    ys, xs = np.nonzero(region)
    same = lambda p, q: (np.abs(p.astype(np.int16) - q).max(1) < 18).mean()  # noqa: E731
    came = same(cb[ys, xs], ca[np.clip(ys - dy, 0, h - 1), np.clip(xs - dx, 0, w - 1)])
    went = same(ca[ys, xs], cb[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)])
    return dx + fx, dy + fy, float(min(came, went))


def _joined(blobs: list[Blob], shape: float) -> list[Blob]:
    """A slow plain thing only differs along its front and back edges. Puts such slivers back together."""
    out: list[Blob] = []
    for b in blobs:
        for i, o in enumerate(out):
            near = np.hypot(b.x - o.x, (b.y - o.y) / shape) < 0.6 * (max(b.w, b.h / shape) + max(o.w, o.h / shape))
            if near and np.hypot(b.vx - o.vx, b.vy - o.vy) < max(0.05, 0.2 * o.speed):
                x0, x1 = min(o.x - o.w / 2, b.x - b.w / 2), max(o.x + o.w / 2, b.x + b.w / 2)
                y0, y1 = min(o.y - o.h / 2, b.y - b.h / 2), max(o.y + o.h / 2, b.y + b.h / 2)
                k = o.area / (o.area + b.area)
                mix = lambda n: k * getattr(o, n) + (1 - k) * getattr(b, n)  # noqa: B023, E731
                out[i] = Blob((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, mix("vx"), mix("vy"), o.area + b.area, mix("sx"), mix("sy"))
                break
        else:
            out.append(b)
    return out


def _held(b: np.ndarray, sides: tuple[list[np.ndarray], list[np.ndarray]]) -> np.ndarray:
    """Mask of sharp edges in b that sit on exactly the same spot in all the frames shortly before, or shortly after.
    While the view moves that means graphics laid over the video, or something the camera follows perfectly."""
    grey = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    fixed = np.zeros(grey.shape, bool)
    for near in sides:
        if not near:
            continue
        m, known = _camera(cv2.cvtColor(near[-1], cv2.COLOR_BGR2GRAY), grey)
        if not known or np.hypot(*(m @ [grey.shape[1] / 2, grey.shape[0] / 2, 1] - [grey.shape[1] / 2, grey.shape[0] / 2])) > 3:
            # Only if the view really went somewhere: behind a slight sway everything stays put.
            fixed |= np.max([cv2.absdiff(b, f).max(axis=2) for f in near], axis=0) < 14
    edge = cv2.morphologyEx(grey, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 25
    around = lambda x: cv2.boxFilter(x.astype(np.float32), -1, (9, 9), normalize=False)  # noqa: E731
    here = around(fixed & edge)
    # A good part of the edges nearby has to be fixed: in a passing view the odd one matches by luck.
    return (fixed & edge & (here >= 10) & (here > 0.25 * around(edge))).astype(np.uint8)


def measure(a: np.ndarray, b: np.ndarray, t: float, dt: float, sides: tuple[list, list] = ((), ())) -> Step:
    """a and b are neighbouring BGR frames, sides a few frames from the third of a second before and after them."""
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    h, w = ga.shape
    m, known = _camera(ga, gb)
    scale, angle = float(np.hypot(m[0, 0], m[1, 0])), float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    centre = m @ np.array([w / 2, h / 2, 1.0]) - [w / 2, h / 2]

    # Take the camera out, then whatever still differs is moving by itself. Sharp edges get slack,
    # because lining them up a fraction of a pixel off also makes a difference.
    warped = cv2.warpAffine(ga, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    warped_colour = cv2.warpAffine(a, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpAffine(np.full((h, w), 255, np.uint8), m, (w, h))
    diff = cv2.GaussianBlur(cv2.absdiff(warped_colour, b).max(axis=2), (3, 3), 0).astype(np.float32)
    slack = cv2.morphologyEx(gb, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
    mask = ((diff > np.maximum(9, 3 * float(np.median(diff))) + 0.25 * slack) & (inside > 250)).astype(np.uint8)
    held = []
    if np.hypot(*centre) > 0.3:  # what holds its place is listed apart, and the strip of view it just uncovered is no mover either
        fixed = cv2.morphologyEx(_held(b, sides), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        _, _, boxes, _ = cv2.connectedComponentsWithStats(fixed)
        held = [((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h) for x, y, bw, bh, n in boxes[1:].tolist() if n > 0.001 * w * h]
        reach = 2 * min(24, 4 + int(np.ceil(np.hypot(*centre)))) + 1
        mask[cv2.dilate(fixed, np.ones((reach, reach), np.uint8)) > 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hulls = sorted((cv2.convexHull(c) for c in shapes), key=cv2.contourArea, reverse=True)[:8]
    blobs, pops = [], []
    for hull in hulls:
        area = cv2.contourArea(hull)
        if area < 0.0005 * w * h:
            break
        region = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), hull, 1)
        dx, dy, explained = _shift(warped, gb, warped_colour, b, region)
        if explained < 0.15 and area > 0.002 * w * h:  # its grey may blend in: look again in the colour that differs most
            c = int(np.argmax(cv2.mean(cv2.absdiff(warped_colour, b), region)[:3]))
            again = _shift(warped_colour[..., c], b[..., c], warped_colour, b, region)
            if again[2] > explained:
                dx, dy, explained = again
        # The faster it went, the less of the swept region it can fill, so the less there is to find.
        ys, xs = np.nonzero(region)
        length = max(1.0, np.hypot(dx, dy))
        along = (xs * dx + ys * dy) / length
        fills = 1 - length / max(float(np.ptp(along)), length)
        if explained < 0.3 * min(1.0, 1.1 * max(fills, 0.3)) and area > 0.002 * w * h:  # no movement explains it: something appeared, vanished or changed
            px, py, pw, ph = cv2.boundingRect(hull)
            pops.append(((px + pw / 2) / w, (py + ph / 2) / h, area / (w * h)))
            continue
        if np.hypot(dx, dy) < 0.5:
            continue
        x, y, bw, bh = cv2.boundingRect(hull)
        # The region covers where it was and where it is, so step half a move forward from the middle.
        cx, cy = xs.mean() + dx / 2, ys.mean() + dy / 2
        slide = m @ np.array([cx, cy, 1.0]) - [cx, cy]
        blobs.append(Blob(float(np.clip(cx / w, 0, 1)), float(np.clip(cy / h, 0, 1)), bw / w, bh / h, dx / w / dt, dy / w / dt,
                          area / (w * h), float(dx + slide[0]) / w / dt, float(dy + slide[1]) / w / dt))
    blobs = _joined(blobs, w / h)
    blobs.sort(key=lambda o: o.area * o.speed, reverse=True)
    return Step(t, dt, -centre[0] / w / dt, -centre[1] / w / dt, (scale - 1) / dt, angle / dt, known, blobs[:3], w / h, len(blobs), pops, cv2.norm(ga, gb, cv2.NORM_L1) < 0.1 * w * h, held)


@dataclass
class Track:
    """One moving thing followed over time."""
    points: list[tuple[float, float, float]] = field(default_factory=list)
    area: float = 0.0
    vel: tuple[float, float] = (0.0, 0.0)
    misfit: list[float] = field(default_factory=list)
    scene: list[tuple[float, float]] = field(default_factory=list)  # speed with the camera taken out
    steps: list[tuple[float, float]] = field(default_factory=lambda: [(0.0, 0.0)])  # measured move into each point

    @property
    def believable(self) -> bool:
        """A real thing goes where its own measured movement says. Tangled scenes make chains that do not."""
        if len(self.points) < 4 or float(np.median(self.misfit)) >= 0.45:
            return False
        if np.median(np.diff([q[0] for q in self.points])) > 0.11:
            return False  # glimpsed now and then: the edges of something standing still in a scene that slides by
        if len(self.points) >= 7:
            return True
        # So few sightings only count if they lead somewhere: specks left over from a camera move jitter to and fro.
        p = np.array(self.points)[:, 1:]
        return float(np.hypot(*(p[-1] - p[0]))) > 0.5 * float(np.hypot(*np.diff(p, axis=0).T).sum())

    @property
    def path(self) -> list[tuple[float, float, float]]:
        """The points, smoothed where it is slow all around: a very slow thing is measured by its edges, which wobbles.
        Anywhere else smoothing would shave off the very moment a ball hits the floor."""
        p, v = np.array(self.points), np.hypot(*self.speeds.T)
        k = [min(6 if v[max(0, i - 3):i + 4].max() < 0.2 else 0, i, len(p) - 1 - i) for i in range(len(p))]
        return [(float(p[i, 0]), *np.median(p[i - n:i + n + 1, 1:], axis=0).tolist()) for i, n in enumerate(k)]

    @property
    def speeds(self) -> np.ndarray:
        """Measured speed into each point, across and down in shares of the picture a second, without single bad readings."""
        p, steps = np.array(self.points), np.array(self.steps)
        went = np.hypot(*np.diff(p[:, 1:], axis=0, prepend=p[:1, 1:]).T)
        steps[np.hypot(*steps.T) > 3 * went + 0.01] = 0  # it claims a move that never happened
        v = steps / np.diff(p[:, 0], prepend=p[0, 0] - 1)[:, None]
        return np.array([np.median(v[max(1, i - 2):i + 3], axis=0) if len(v) > 1 else v[0] for i in range(len(v))])

    @property
    def stays_put(self) -> bool:
        """It moves plenty but gets nowhere, like a wheel or a waving flag."""
        xy = np.array(self.path)[:, 1:]
        return float(np.ptp(xy, axis=0).max()) < min(0.08, 0.25 * float(np.hypot(*np.array(self.steps).T).sum()))

    def stops(self) -> list[tuple[float, float]]:
        """(stopped, went again) for each pause in the middle of real movement."""
        p, out = self.path, []
        for i in range(2, len(p) - 2):
            (t0, x0, y0), (t1, x1, y1) = p[i - 1], p[i]
            if t1 - t0 < 0.3 or np.hypot(x1 - x0, y1 - y0) > 0.05:
                continue
            # The usual speed on either side. The very last sighting before a stop is only a sliver, and often off.
            fast = [np.median([np.hypot(q[1] - r[1], q[2] - r[2]) / (q[0] - r[0]) for r, q in zip(near, near[1:])])
                    for near in (p[max(0, i - 7):i], p[i:i + 7])]
            if min(fast) > 0.08:
                out.append((t0, t1))
        return out

    def turns(self) -> list[tuple[float, str]]:
        """Moments the thing reverses, such as a ball hitting the floor."""
        out = []
        names = {1: ("right to left", "left to right"), 2: ("down to up", "up to down")}
        for axis in (1, 2):
            v = [p[axis] for p in self.path]
            # The middle of a slow thing can wobble, so its own measured moves have to agree that it went back.
            k = np.array([k[axis - 1] for k in self.steps])
            k = np.median([np.r_[k[:1], k[:-1]], k, np.r_[k[1:], k[-1:]]], axis=0)  # one bad reading is not a turn
            moved = np.cumsum(k)
            hi = lo = 0
            going = 0
            for i in range(1, len(v)):
                if v[i] > v[hi]:
                    hi = i
                if v[i] < v[lo]:
                    lo = i
                if going >= 0 and v[hi] - v[i] > 0.04 and moved[hi] - moved[i] > 0.03:
                    if going:
                        out.append((self.points[hi][0], names[axis][0]))
                    going, lo = -1, i
                elif going <= 0 and v[i] - v[lo] > 0.04 and moved[i] - moved[lo] > 0.03:
                    if going:
                        out.append((self.points[lo][0], names[axis][1]))
                    going, hi = 1, i
        return sorted(out)


def tracks(steps: list[Step], cuts=()) -> list[Track]:
    """Joins blobs into things followed over time. Needs steps measured on every frame."""
    if steps and np.median([s.movers for s in steps]) >= 5:
        return []  # a scene where everything moves: any chain of patches would be a guess
    live: list[Track] = []
    done: list[Track] = []
    cuts = list(cuts)
    for s in steps:
        t = s.t + s.dt
        if any(s.t < c <= t + 1e-6 for c in cuts):
            done += live
            live = []
        free = list(s.blobs)
        for tr in sorted(live, key=lambda k: -len(k.points)):
            lt, lx, ly = tr.points[-1]
            gap = t - lt
            px, py = lx + tr.vel[0] * gap, ly + tr.vel[1] * gap

            def miss(b):  # guess forwards, or backwards from the new sighting: a bounce only fits the second
                ahead = np.hypot(b.x - px, b.y - py)
                # Guessing far back, or to a thing of another size, would let a spinning wheel claim whatever ended nearby.
                if gap > 0.12 and not (gap < 0.2 and 1 / 3 < b.area / tr.area < 3):
                    return ahead
                return min(ahead, np.hypot(b.x - b.sx * gap - lx, b.y - b.sy * gap * s.shape - ly))
            best = min(free, key=miss, default=None)
            if best and miss(best) < 0.08:
                free.remove(best)
                tr.vel = ((best.x - lx) / gap, (best.y - ly) / gap)
                want = best.sx * gap, best.sy * gap * s.shape
                tr.scene.append((best.vx, best.vy))
                tr.steps.append(want)
                tr.misfit.append(np.hypot(best.x - lx - want[0], best.y - ly - want[1]) / max(np.hypot(*want), 0.004))
                tr.points.append((t, best.x, best.y))
                tr.area = max(tr.area, best.area)
        for b in free:
            live.append(Track([(t, b.x, b.y)], b.area, (b.sx, b.sy * s.shape), scene=[(b.vx, b.vy)]))
        done += [k for k in live if t - k.points[-1][0] > 0.35]
        live = [k for k in live if t - k.points[-1][0] <= 0.35]
    out: list[Track] = []
    for tr in sorted((k for k in done + live if k.believable), key=lambda k: k.points[0][0]):
        t, x, y = tr.points[0]
        for o in out:  # it set off from where something about its size came to rest: the same thing after a pause
            lt, lx, ly = o.points[-1]
            if (lt < t and np.hypot(x - lx, y - ly) < 0.05 and 1 / 3 < tr.area / o.area < 3
                    and not any(lt < c <= t for c in cuts) and not o.stays_put and not tr.stays_put):
                for name in ("points", "misfit", "scene", "steps"):
                    getattr(o, name).extend(getattr(tr, name))
                break
        else:
            out.append(tr)
    return sorted((k for k in out if not k.stays_put), key=lambda k: -len(k.points) * k.area ** 0.5)


def _spots(seen: list[tuple[float, float, float]], rate: float = 0.0, least: float = 0.4) -> list[tuple[float, float, float, float]]:
    """(start, end, x, y) of places that keep coming back for at least `least` seconds, from (time, x, y) sightings. Longest first.
    rate is the fewest sightings a second that count."""
    spots: list[list[tuple[float, float, float]]] = []
    for t, x, y in seen:
        for spot in spots:
            if t - spot[-1][0] < 0.25 and np.hypot(*(np.mean(spot[-8:], axis=0)[1:] - (x, y))) < 0.05:
                spot.append((t, x, y))
                break
        else:
            spots.append([(t, x, y)])
    out = []
    for spot in spots:
        a = np.array(spot)
        if a[-1, 0] - a[0, 0] >= least and len(a) > rate * (a[-1, 0] - a[0, 0]) and np.ptp(a[:, 1:], axis=0).max() < 0.12:
            out.append((float(a[0, 0]), float(a[-1, 0]), *a[:, 1:].mean(axis=0).tolist()))
    return sorted(out, key=lambda o: o[0] - o[1])


def _others(seen: list[tuple[float, float, float]], things: list[Track]) -> list[tuple[float, float, float]]:
    """Sightings that do not belong to a followed thing."""
    ours = [q for tr in things for q in tr.points]
    return [o for o in seen if not any(abs(o[0] - q[0]) < 1e-6 and np.hypot(o[1] - q[1], o[2] - q[2]) < 0.02 for q in ours)]


def in_place(steps: list[Step], things: list[Track]) -> list[tuple[float, float, float, float]]:
    """(start, end, x, y) of spots that keep moving without going anywhere: wheels, flags, flickering screens."""
    if steps and np.median([s.movers for s in steps]) >= 5:
        return []
    # While the camera moves, the edges of things standing still in the scene leave a speck now and then.
    sliding = bool(steps) and np.median([s.camera_speed for s in steps]) > 0.03
    spots = _spots(_others([(s.t + s.dt, x, y) for s in steps for x, y in [(b.x, b.y) for b in s.blobs if not b.holds] + [p[:2] for p in s.pops]],
                           things), 0.6 / steps[0].dt if sliding else 0.0)
    fixed = held(steps, things)
    spots = [p for p in spots if not any(np.hypot(p[2] - q[2], p[3] - q[3]) < 0.1 for q in fixed)]
    # A followed thing easing to a stop, or off again, is not a second thing moving in place.
    ends = [q for tr in things for q in (tr.points[0], tr.points[-1])]
    return [p for p in spots if not any(p[0] - 0.3 < q[0] < p[1] + 0.3 and np.hypot(p[2] - q[1], p[3] - q[2]) < 0.06 for q in ends)][:3]


def held(steps: list[Step], things: list[Track] = ()) -> list[tuple[float, float, float, float]]:
    """(start, end, x, y) of what holds its place on screen while the view moves behind it."""
    return _spots(_others([(s.t + s.dt, x, y) for s in steps
                           for x, y in [h[:2] for h in s.held] + [(b.x, b.y) for b in s.blobs if b.holds]], things), least=0.6)[:4]


@dataclass
class Scan:
    fps: float
    start: float
    end: float
    steps: list[Step]
    cuts: list[float]
    flashes: list[tuple[float, float]]
    fades: list[tuple[float, str]]
    seen_to: float = 0.0   # where the picture really ends, which a cut-off file does not say
    damaged: bool = False  # ffmpeg met broken data on the way
    busy: list[tuple[float, float]] = field(default_factory=list)  # changing too much to tell cuts from movement

    def pops(self, things: list[Track] = ()) -> list[tuple[float, float, float, float]]:
        """(time, x, y, area) of one-off changes in place, such as a light coming on or a caption appearing.
        Changes where one of the followed things is passing at that moment are that thing, not an event."""
        def passing(t, x, y):
            for tr in things:
                near = np.array([q[1:] for q in tr.points if abs(q[0] - t) < 0.12])
                if not len(near):
                    continue
                room = 0.06 + (float(np.abs(np.diff(near, axis=0)).max()) if len(near) > 1 else 0)  # and one step further
                if (near.min(axis=0) - room < (x, y)).all() and ((x, y) < near.max(axis=0) + room).all():
                    return True
            return False
        seen: list[tuple[float, float, float]] = []
        out = []
        if self.steps and np.mean([s.movers + len(s.pops) for s in self.steps]) >= 4:
            return out  # everything is changing, so no one change stands out
        for s in self.steps:
            if len(s.pops) > 3:
                continue  # the whole picture jumped
            for x, y, area in s.pops:
                if not any(s.t - t < 0.25 and np.hypot(x - px, y - py) < 0.12 for t, px, py in seen) and not passing(s.t + s.dt, x, y):
                    out.append((s.t + s.dt, x, y, area))
                seen.append((s.t, x, y))
        # A place that keeps changing, like a spinning wheel or a flickering screen, is not a one-off.
        return [p for p in out if sum(np.hypot(p[1] - x, p[2] - y) < 0.12 and abs(p[0] - t) < 1 for t, x, y in seen) <= 6]

    def bursts(self, calm: bool = False) -> list[tuple[float, float, float]]:
        """(start, end, peak) for stretches that move clearly more than the rest.

        calm: only look where the camera is calm, so a big camera swing cannot hide a person's quick move.
        """
        steps = [s for s in self.steps if not calm or s.camera_speed < 0.12]
        if not steps:
            return []
        e = np.array([s.energy - calm * s.camera_speed for s in steps])
        t = np.array([s.t for s in steps])
        k = max(1, round(0.2 / max(np.median(np.diff(t)), 1e-3))) if len(t) > 1 else 1
        e = np.convolve(np.pad(e, k // 2, mode="edge"), np.ones(k) / k, "valid")[: len(t)]
        limit = max(0.08, float(np.median(e)) * 1.8, float(e.max()) * 0.3)
        out: list[list[float]] = []
        for s, v in zip(steps, e):
            if v < limit:
                continue
            if out and s.t - out[-1][1] <= 0.3:
                out[-1][1:] = [s.t + s.dt, max(out[-1][2], v)]
            else:
                out.append([s.t, s.t + s.dt, v])
        return [(float(a), float(b), float(p)) for a, b, p in out if b - a >= 0.1]


def _glow(th: np.ndarray, i: int, fps: float) -> tuple[int, int] | None:
    """Frames after frame i to the brightest point of a burst of light and to half faded, or None if this is not one.

    An explosion or light leak lights up the same scene and then clears bit by bit. A new shot that is simply bright,
    such as one with a lot of sky, shows another scene, stays bright and leaves at once.
    """
    part = th[i:i + 2 + round(1.2 * fps)]
    if len(part) < 3:
        return None
    white = part.min(axis=3) > 215
    lit = white | ((part.max(axis=3) > 190) & ((part - part[0]).max(axis=3) > 50))  # coloured light too
    for on in (white, lit):
        share = on.mean(axis=(1, 2))
        peak = int(share[1:1 + max(2, round(0.2 * fps))].argmax()) + 1
        rise = share[peak] - share[0]
        end = next((k for k in range(peak + 1, len(share)) if share[k] <= share[0] + rise / 2), None)
        if rise < 0.12 or end is None or (on is lit and end > 0.8 * fps):  # colour that stays is a brighter picture
            continue
        apart = lambda x, y: float(np.abs(part[x] - part[y]).mean())  # noqa: E731
        if end > 0.2 * fps and apart(end - 1, end) > 0.5 * apart(0, end - 1):  # gone in one frame
            continue
        if on is lit and apart(0, end) > 0.6 * apart(0, peak) and not _lined_up(part[0], part[1], ~on[1]):
            continue  # a new shot opening in coloured light: the old one neither comes back nor shows through the light
        if _lined_up(part[0], part[1], on[0] | on[1]) or _lined_up(part[0], part[end], on[0] | on[end]):
            return peak, end
    return None


def _lined_up(before: np.ndarray, after: np.ndarray, light: np.ndarray) -> bool:
    """Whether two pictures show the same scene, going by the parts without light on them."""
    seen = cv2.dilate(light.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0  # the edge of the light is not detail
    if seen.sum() < 0.15 * seen.size:
        return False
    a, b = ((x.mean(axis=2) - cv2.blur(x.mean(axis=2), (5, 5)))[seen] for x in (before, after))  # detail, not its glow
    return float((a * b).sum()) > 0.5 * float(np.sqrt((a * a).sum() * (b * b).sum()))


def _same(before: np.ndarray, after: np.ndarray, jump: float) -> bool:
    """Whether a picture is the one from before the jump again, give or take some movement in between."""
    off = np.abs(after - before).mean() / 255
    if off >= 0.5 * jump:
        return False
    if off < max(0.3 * jump, 0.04):
        return True
    a, b = (x.mean(axis=2) - x.mean() for x in (before, after))
    return float((a * b).sum()) > 0.5 * float(np.sqrt((a * a).sum() * (b * b).sum()))


def _changes(thumbs: np.ndarray, times: np.ndarray, fps: float):
    """Cuts, flashes and fades from small colour copies of every frame."""
    cuts, flashes, fades = [], [], []
    n = len(thumbs)
    if n < 3:
        return cuts, flashes, fades
    th = thumbs.astype(np.float32)
    d = np.abs(np.diff(th, axis=0)).mean(axis=(1, 2, 3)) / 255  # d[i]: frame i to i + 1
    reach = max(2, round(0.2 * fps))
    # A new shot replaces the picture, however dark or flat it is: big next to its own contrast, and nothing lines up.
    grey = th.mean(axis=3)
    grey = grey - grey.mean(axis=(1, 2), keepdims=True)
    power = np.sqrt((grey ** 2).sum(axis=(1, 2)))
    alike = (grey[1:] * grey[:-1]).sum(axis=(1, 2)) / np.maximum(1, power[1:] * power[:-1])
    spread = np.abs(th - th.mean(axis=(1, 2), keepdims=True)).mean(axis=(1, 2, 3)) / 255
    new = (d > 0.012) & (d > 0.9 * np.maximum(spread[1:], spread[:-1])) & (alike < 0.5)
    i = clearing = 0
    while i < len(d):
        if i < clearing and not new[i]:  # light fading, not a change of its own
            i += 1
            continue
        around = np.r_[d[max(0, i - 8):i], d[i + 1:i + 9]]
        around = around[around > 0.001]  # screen recordings repeat frames, which would make any change look sudden
        around = np.r_[around, np.zeros(max(0, 3 - len(around)))]
        rival = np.sort(around)[-2]
        if d[i] > 0.09 or new[i]:  # a strong change only has to beat what is close by, so quick cuts do not hide each other
            rival = min(rival, np.sort(np.r_[d[max(0, i - 3):i], d[i + 1:i + 4]])[-2:].min(initial=1))
        if (d[i] < 0.045 and not new[i]) or d[i] < 2.5 * np.median(around) or d[i] < 1.5 * rival:
            i += 1
            continue
        # If the old picture comes straight back it was a flash, not a new shot. The shot after a quick cut is only
        # somewhat like the old one; a small flash over a moving picture leaves a small difference too.
        back = next((j for j in range(i + 2, min(n, i + 2 + reach)) if _same(th[i], th[j], d[i])), None)
        # The far end of a burst of light: white clears and the picture from just before it is back. Looks no further
        # back than the last cut, or the way back from a short bright shot would count as one.
        white = [f.min(axis=2) > 215 for f in (th[i], th[i + 1])]
        first = max(0, i - round(0.6 * fps), int(np.searchsorted(times, cuts[-1] - 1e-6)) if cuts else 0)
        if white[0].mean() - white[1].mean() > 0.04 and any(
                np.abs(th[i + 1] - f).mean() / 255 < 0.5 * d[i] and _lined_up(f, th[i + 1], (f.min(axis=2) > 215) | white[1])
                for f in th[first:i]):
            i += 1
            continue
        glow = None if back else _glow(th, i, fps)
        if glow:
            flashes.append((float(times[i + 1]), glow[1] / fps))
            clearing = i + glow[1]
            i += glow[0]
        elif back:
            flashes.append((float(times[i + 1]), float(times[back] - times[i + 1])))
            i = back
        else:
            # A cut has to stand out from the calm frames on both sides. One other jump a side is let off: the next cut.
            sides = [np.sort(x[x > 0.001])[-2:-1] for x in (d[max(0, i - 4):i], d[i + 1:i + 5])]
            calm = max((float(x[0]) for x in sides if len(x)), default=0.0) if d[i] > 0.09 or new[i] else np.sort(around)[-2]
            clear = d[i] > 1.8 * calm
            if clear and (not cuts or times[i + 1] - cuts[-1] > 0.12):  # one edit can pass through an in-between frame
                cuts.append(float(times[i + 1]))
            i += 1
    light = th.mean(axis=(1, 2, 3))
    dark = light < 12
    for i in range(1, n):
        if dark[i] and not dark[i - 1] and not any(abs(times[i] - c) < 0.1 for c in cuts):
            fades.append((float(times[i]), "fades to black"))
        if dark[i - 1] and not dark[i] and not any(abs(times[i] - c) < 0.1 for c in cuts):
            fades.append((float(times[i]), "comes up from black"))
    return cuts, flashes, fades


def _spread(steps: list[Step]) -> list[Step]:
    """Screen recordings repeat frames: a picture made 30 times a second and saved at 60 goes nowhere, then twice as far.
    Shares the camera's move out over the repeats before it, so they do not read as a still camera."""
    steps = steps[1:] if len(steps) > 1 and steps[0].repeat else steps  # ffmpeg can repeat the first frame after a jump
    out = list(steps)
    for i, s in enumerate(steps):
        k = 0
        while k < 3 and i - k > 0 and steps[i - k - 1].repeat:
            k += 1
        if s.repeat or not 0 < k < 3 or s.t - steps[i - k].t > (k + 0.5) * s.dt:  # a longer pause is a real one
            continue
        part = {n: getattr(s, n) / (k + 1) for n in ("pan", "tilt", "zoom", "roll")} | {"camera_known": s.camera_known}
        out[i - k:i + 1] = [replace(q, **part) for q in out[i - k:i + 1]]
    while len(out) > 1 and out[-1].repeat and not steps[max(0, len(out) - 4)].repeat:  # nothing after it to share out
        out.pop()
    return out


def _busy(thumbs: np.ndarray, times: np.ndarray, fps: float) -> list[tuple[float, float]]:
    """Stretches where so much changes from frame to frame that a cut would not stand out."""
    if len(thumbs) < 4:
        return []
    d = np.abs(np.diff(thumbs.astype(np.float32), axis=0)).mean(axis=(1, 2, 3)) / 255
    k = min(len(d), max(3, round(0.8 * fps)))
    share = np.convolve(d > 0.07, np.ones(k) / k, "valid")  # of the frames in the window starting here
    out: list[list[float]] = []
    for i in np.flatnonzero(share >= 0.5):
        wild = i + np.flatnonzero(d[i:i + k] > 0.07)
        a, b = float(times[wild[0]]), float(times[wild[-1] + 1])
        if out and a <= out[-1][1] + 0.5:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def scan(m: Media, start: float = 0.0, end: float | None = None, fps: float | None = None,
         every: int | None = None, crop=None) -> Scan:
    """Looks at every frame for cuts and flashes. Movement is measured on every `every`th neighbouring pair."""
    end = m.duration if end is None else min(end, m.duration)
    fps = fps or min(m.fps, 30.0)
    every = every or max(1, round(fps / 10))
    thumbs, times, complaints = [], [], []

    apart = max(1, round(fps / 9))  # three frames either side reach a third of a second

    def pairs():
        near = deque()  # (number, seconds, frame) from 3 * apart before the pair being measured to 3 * apart after it

        def job(i):
            at = {n: (t, f) for n, t, f in near}
            if i not in at or i - 1 not in at or (i - 1) % every:
                return None
            before, after = ([at[i + k * apart][1] for k in side if i + k * apart in at] for side in ((-1, -2, -3), (1, 2, 3)))
            return at[i - 1][1], at[i][1], at[i][0] - 1 / fps, 1 / fps, tuple(x if len(x) == 3 else [] for x in (before, after))

        i = -1
        for i, (t, f) in enumerate(frames(m, fps, start, end, WIDTH, crop, complaints)):
            thumbs.append(cv2.resize(f, (32, 18), interpolation=cv2.INTER_AREA))
            times.append(t)
            near.append((i, t, f))
            if len(near) > 6 * apart + 1:
                near.popleft()
            if made := job(i - 3 * apart):
                yield made
        for late in range(i - 3 * apart + 1, i + 1):
            if made := job(late):
                yield made

    steps, waiting, source = [], deque(), pairs()
    with ThreadPoolExecutor(WORKERS) as pool:
        for job in islice(source, 4 * WORKERS):
            waiting.append(pool.submit(measure, *job))
        while waiting:
            steps.append(waiting.popleft().result())
            for job in islice(source, 1):
                waiting.append(pool.submit(measure, *job))
    if not times:
        raise VideoError("There is no picture in that stretch. The picture may stop earlier than the file says: skim shows where."
                         if start else "ffmpeg opened this file but could not decode any picture from it.")
    k = max(1, round(fps / 30))  # judged at the same pace whatever the file's rate, so skim and watch agree
    cuts, flashes, fades = _changes(np.stack(thumbs[::k]), np.array(times[::k]), fps / k)
    if k > 1:  # then pin each cut to the exact frame
        jump = {t: float(cv2.norm(p, q, cv2.NORM_L1)) for t, p, q in zip(times[1:], thumbs, thumbs[1:])}
        cuts = [max((t for t in jump if c - k / fps < t <= c + 1e-6), key=jump.get, default=c) for c in cuts]
    # Movement measured across a cut or flash edge means nothing.
    edges = cuts + [t for t, _ in flashes] + [t + d for t, d in flashes]
    steps = [s for s in steps if not any(s.t < e - 1e-3 and e <= s.t + s.dt + 1e-3 for e in edges)]
    ended = any("premature" in x or "partial file" in x for x in complaints)
    return Scan(fps, start, end, _spread(steps), cuts, flashes, fades, times[-1] + 1 / fps, bool(complaints) and not ended,
                _busy(np.stack(thumbs[::k]), np.array(times[::k]), fps / k))
