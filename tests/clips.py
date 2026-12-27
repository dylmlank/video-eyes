"""Draws test videos whose movement, cuts and sounds are known exactly."""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, SR = 640, 360, 30, 22050


def texture(seed: int, w: int = W, h: int = H, tint=(1.0, 1.0, 1.0)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for cell in (80, 32, 12):
        small = rng.uniform(0, 1, (h // cell + 2, w // cell + 2, 3)).astype(np.float32)
        img += cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(img / 3 * 200 * np.array(tint, np.float32) + 20, 0, 255).astype(np.uint8)


def ball(frame: np.ndarray, x: float, y: float, r: int = 26, color=(40, 90, 240)) -> np.ndarray:
    out = frame.copy()
    c = (int(round(x)), int(round(y)))
    cv2.circle(out, c, r, color, -1, cv2.LINE_AA)
    cv2.circle(out, (c[0] - r // 3, c[1] - r // 3), r // 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(out, c, r, (20, 20, 20), 2, cv2.LINE_AA)
    return out


def clicks(duration: float, times, freq: float = 1500.0) -> np.ndarray:
    a = np.zeros(int(duration * SR), np.float32)
    n = int(0.05 * SR)
    tone = np.sin(2 * np.pi * freq * np.arange(n) / SR) * np.exp(-np.arange(n) / (0.01 * SR))
    for t in times:
        i = int(t * SR)
        m = min(n, len(a) - i)
        if m > 0:
            a[i:i + m] += 0.8 * tone[:m].astype(np.float32)
    return a


def write(path, frames, fps: float = FPS, audio: np.ndarray | None = None, extra=()) -> Path:
    path = Path(path)
    frames = iter(frames)
    first = next(frames)
    h, w = first.shape[:2]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if audio is not None:
        wav = path.with_name(path.stem + "_tmp.wav")
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(SR)
            f.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        cmd += ["-i", str(wav)]
    if path.suffix != ".gif":
        cmd += ["-pix_fmt", "yuv420p", *(["-preset", "ultrafast", "-crf", "16"] if path.suffix == ".mp4" else [])]
    p = subprocess.Popen([*cmd, *extra, str(path)], stdin=subprocess.PIPE)
    p.stdin.write(first.tobytes())
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    if audio is not None:
        wav.unlink()
    return path


def convert(src, dst, *args) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), *args, str(dst)], check=True)
    return Path(dst)


CUTS, HITS = [1.5, 3.0], [0.5, 1.5, 2.25, 3.0, 4.0]


def three_shots():
    """4.5 s: three textured shots with a moving ball, cuts at 1.5 and 3.0, clicks at HITS."""
    bgs = [texture(1, tint=(1, .5, .5)), texture(2, tint=(.5, 1, .5)), texture(3, tint=(.5, .5, 1))]
    for i in range(int(4.5 * FPS)):
        yield ball(bgs[i // 45], 80 + (i % 45) * 8, 180)


BIG = (1600, 900)


def pan(dx: float, dy: float = 0, n: int = 45, start=(300, 200), seed: int = 7, mover=None):
    """A camera sliding over a large scene by dx, dy pixels a frame. mover(i) gives a ball's screen x, y."""
    big = texture(seed, *BIG)
    for i in range(n):
        x, y = start[0] + dx * i, start[1] + dy * i
        f = cv2.getRectSubPix(big, (W, H), (x + W / 2, y + H / 2))
        yield ball(f, *mover(i)) if mover else f


def zoom(rate: float, n: int = 45, seed: int = 8):
    big = texture(seed, *BIG)
    for i in range(n):
        m = cv2.getRotationMatrix2D((BIG[0] / 2, BIG[1] / 2), 0, (1 + rate) ** i)
        m[:, 2] -= [BIG[0] / 2 - W / 2, BIG[1] / 2 - H / 2]
        yield cv2.warpAffine(big, m, (W, H), flags=cv2.INTER_LINEAR)


def still_with(mover, n: int = 45, seed: int = 9, flat: bool = False, r: int = 26):
    bg = np.full((H, W, 3), 120, np.uint8) if flat else texture(seed)
    for i in range(n):
        yield ball(bg, *mover(i), r=r)


def bounce(i: int, period: int = 24, top: float = 60, floor: float = 310):
    """A ball that hits the floor every `period` frames, first at period / 2."""
    u = ((i + period / 2) % period) / period * 2 - 1
    return 320.0, top + (floor - top) * u * u
