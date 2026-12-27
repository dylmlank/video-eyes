"""Opens a video and hands out frames and sound on one clock: seconds from the start of the file."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

SR = 22050
CACHE = Path(tempfile.gettempdir()) / "video-eyes"


class VideoError(Exception):
    """A problem worth telling the user about in plain words."""


@dataclass(frozen=True)
class Media:
    path: str
    title: str
    duration: float
    fps: float
    width: int
    height: int
    has_audio: bool
    key: str


def _run(cmd: list[str], timeout: float = 120) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout)
    except FileNotFoundError:
        raise VideoError(f"{cmd[0]} is not installed or not on PATH.") from None
    except subprocess.TimeoutExpired:
        raise VideoError(f"{cmd[0]} took too long on this file.") from None


def _rate(text: str | None) -> float:
    num, _, den = (text or "0").partition("/")
    try:
        return float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _measured_duration(path: str) -> float:
    """For files that do not state a length, such as browser recordings."""
    out = _run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:v:0", "-c", "copy",
                "-progress", "-", "-f", "null", "-"], timeout=600).stdout.decode(errors="replace")
    times = [line.split("=")[1] for line in out.splitlines() if line.startswith("out_time_us=")]
    return max((int(t) / 1e6 for t in times if t.lstrip("-").isdigit()), default=0.0)


def _download(url: str) -> tuple[Path, str]:
    """Saves the video behind a link in a temp folder and keeps it a week, so going back to it is quick."""
    root = CACHE / "links"
    for old in root.glob("*"):
        if old.is_dir() and time.time() - old.stat().st_mtime > 7 * 86400:
            shutil.rmtree(old, ignore_errors=True)
    folder = root / hashlib.sha1(url.encode()).hexdigest()[:16]
    title = folder / "title.txt"
    if not title.is_file():
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        r = _run([sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist", "--no-progress", "--js-runtimes", "node",
                  "--max-filesize", "4G", "--socket-timeout", "20", "-f", "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
                  "--encoding", "utf-8", "--no-simulate", "--print", "title", "-o", str(folder).replace("%", "%%") + "/video.%(ext)s", "--", url], timeout=1800)
        if r.returncode or not list(folder.glob("video.*")):
            shutil.rmtree(folder, ignore_errors=True)
            why = [x for x in r.stderr.decode("utf-8", "replace").splitlines() if x.startswith("ERROR")]
            raise VideoError(_why_not(why[-1][6:].strip() if why else "no video was found there"))
        title.write_text(r.stdout.decode("utf-8", "replace").strip().splitlines()[0], encoding="utf-8")
    return next(folder.glob("video.*")), title.read_text(encoding="utf-8")


def _why_not(why: str) -> str:
    low = why.lower()
    if any(k in low for k in ("sign in", "log in", "login", "private", "members")):
        hint = "The site wants a login for this one. Save the video yourself and give me the file."
    elif any(k in low for k in ("403", "429", "forbidden", "too many")):
        hint = "The site is refusing downloads right now. Updating yt-dlp often fixes this; otherwise save the file yourself."
    elif "unsupported url" in low:
        hint = "There is no video I can find on that page."
    else:
        hint = "Check that the link opens in a browser."
    return f"Could not download that link. {hint} (yt-dlp said: {why[:300]})"


def open_source(source: str) -> Media:
    source = source.strip().strip('"')
    if source.lower().startswith(("http://", "https://")):
        path, title = _download(source)
        return _probe(path, title)
    p = Path(source).expanduser()
    if p.is_dir():
        raise VideoError(f"That is a folder, not a video: {p}")
    if not p.is_file():
        raise VideoError(f"Could not find that file: {p}")
    return _probe(p.resolve(), p.name)


def _probe(p: Path, title: str) -> Media:
    r = _run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(p)])
    info = json.loads(r.stdout or b"{}")
    streams = info.get("streams", [])
    if not streams:
        why = r.stderr.decode(errors="replace").strip().splitlines()
        raise VideoError(f"Could not read {p.name} as a video. {why[-1] if why else ''}".strip())
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if not video or not video.get("width"):
        raise VideoError(f"{p.name} has sound but no picture to watch.")

    w, h = int(video["width"]), int(video["height"])
    sar = _rate((video.get("sample_aspect_ratio") or "1:1").replace(":", "/")) or 1.0
    w = round(w * sar)
    turn = next((s["rotation"] for s in video.get("side_data_list", []) if "rotation" in s), 0)
    if round(abs(float(turn))) % 180 == 90:
        w, h = h, w
    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate")) or 30.0
    duration = float(info.get("format", {}).get("duration") or video.get("duration") or 0) or _measured_duration(str(p))
    if duration <= 0:
        raise VideoError(f"{p.name} has no playable length.")
    st = p.stat()
    key = hashlib.sha1(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    return Media(str(p), title, duration, fps, w, h, any(s.get("codec_type") == "audio" for s in streams), key)


def frames(m: Media, fps: float, start: float = 0.0, end: float | None = None, width: int = 320,
           crop: tuple[float, float, float, float] | None = None, complaints: list[str] | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yields (seconds, BGR picture) at a steady rate. crop is x, y, w, h as fractions of the picture.
    What ffmpeg found wrong with the file is added to complaints; it says nothing about a healthy one."""
    end = m.duration if end is None else min(end, m.duration)
    cw, ch = (m.width * crop[2], m.height * crop[3]) if crop else (m.width, m.height)
    w = max(2, round(width / 2) * 2)
    h = max(2, round(w * ch / cw / 2) * 2)
    vf = [f"fps={fps}:start_time=0"]
    if crop:
        vf.append(f"crop=iw*{crop[2]}:ih*{crop[3]}:iw*{crop[0]}:ih*{crop[1]}")
    vf.append(f"scale={w}:{h}:flags=area")
    # Big phone and 4K footage decodes far faster on the graphics card; fall back if that yields nothing.
    tries = [["-hwaccel", "auto"], []] if m.width * m.height > 1920 * 1088 else [[]]
    for accel in tries:
        # Some cut-off files give nothing at all once asked to jump, even to 0.
        jump = ["-ss", f"{start:.4f}"] if start > 0 else []
        cmd = ["ffmpeg", "-nostdin", "-v", "error", *accel, *jump, "-i", m.path, "-t", f"{max(end - start, 0):.4f}",
               "-map", "0:v:0", "-an", "-sn", "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        said = tempfile.TemporaryFile()
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=said, bufsize=10 ** 7)
        n = 0
        try:
            while len(buf := p.stdout.read(w * h * 3)) == w * h * 3:
                yield start + n / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                n += 1
        finally:
            p.kill()
            p.stdout.close()
            p.wait()
            said.seek(0)
            lines = said.read().decode(errors="replace").splitlines()
            said.close()
            if complaints is not None and n:
                complaints += [x for x in lines if not re.search("hwaccel|hardware|device", x, re.I)]
        if n:
            return


def audio(m: Media, start: float = 0.0, end: float | None = None, sr: int = SR) -> np.ndarray:
    if not m.has_audio:
        return np.zeros(0, np.float32)
    end = m.duration if end is None else min(end, m.duration)
    # aresample pads a late-starting sound track so it stays in step with the picture.
    jump = ["-ss", f"{start:.4f}"] if start > 0 else []
    r = _run(["ffmpeg", "-nostdin", "-v", "error", *jump, "-i", m.path, "-t", f"{max(end - start, 0):.4f}",
              "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], timeout=900)
    return np.frombuffer(r.stdout[: len(r.stdout) // 4 * 4], np.float32)
