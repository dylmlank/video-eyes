"""Reads the sound track: hits, beats, loudness, silence, changes in the music, and speech."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .media import SR, Media, audio

HOP = 256  # 12 ms
CLEAR = 1.08  # how much harder the beat is hit than the steps between before it stops being a guess


@dataclass
class Sound:
    hits: list[tuple[float, float]] = field(default_factory=list)  # (time, strength 0-1)
    beats: list[float] = field(default_factory=list)
    bpm: float | None = None
    sure: bool = True  # False when the beat could as well fall between the ones listed
    silences: list[tuple[float, float]] = field(default_factory=list)
    changes: list[float] = field(default_factory=list)
    level_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    level: np.ndarray = field(default_factory=lambda: np.zeros(0))  # dB, 0 is full scale

    def hits_at(self) -> list[float]:
        return [t for t, _ in self.hits]


def analyse(y: np.ndarray, offset: float = 0.0) -> Sound:
    import librosa  # slow to load, so only when there is sound to read

    out = Sound()
    if len(y) < SR // 4:
        return out
    frame = 1024
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=HOP)[0]
    db = librosa.amplitude_to_db(rms, ref=1.0, amin=1e-5, top_db=None)
    t = np.arange(len(db)) * HOP / SR
    out.level_t, out.level = t + offset, db
    if db.max() < -60:
        return out

    quiet = db < max(-55.0, float(np.percentile(db, 95)) - 45)
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False].astype(int)))
    out.silences = [(float(a * HOP / SR + offset), float(min(b, len(t)) * HOP / SR + offset))
                    for a, b in zip(edges[::2], edges[1::2]) if (b - a) * HOP / SR >= 0.4]

    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, n_fft=1024)
    top = float(env.max())
    if top > 1.0:
        peaks = librosa.util.peak_pick(env, pre_max=4, post_max=4, pre_avg=20, post_avg=20, delta=max(0.12 * top, 0.5), wait=6)
        out.hits = [(float(librosa.frames_to_time(p, sr=SR, hop_length=HOP) + offset), float(env[p] / top)) for p in peaks]
        _beats(librosa, env, rms, out, offset)
    if len(y) > 6 * SR:
        out.changes = _changes(librosa, y, offset)
    return out


def _beats(librosa, env, rms, out: Sound, offset: float) -> None:
    """Works in 20 s stretches, so songs that change tempo and videos with music in one part both read right."""
    size = int(20 * SR / HOP)
    n = max(1, round(len(env) / size))
    tempos, parts = [], []
    for part in np.array_split(np.arange(len(env)), n):
        e = env[part]
        if len(e) * HOP / SR < 4:
            continue
        a, b = (x * HOP / SR + offset for x in (part[0], part[-1]))
        frames, lean = _grid([(t - a, s) for t, s in out.hits if a <= t <= b], e, rms[part]) or (None, CLEAR)
        if frames is None:  # played too loosely for one grid: follow it from hit to hit
            _, frames = librosa.beat.beat_track(onset_envelope=e, sr=SR, hop_length=HOP, units="frames")
        if len(frames) < 6 or _repeats(e, float(np.median(np.diff(frames)))) < 0.25:
            continue
        parts.append((part[0], e, np.asarray(frames), lean))
    for i, (first, e, frames, lean) in enumerate(parts):
        # One song keeps one beat. Where two parts disagree by half a beat, the clearer part decides for both.
        gap = float(np.polyfit(np.arange(len(frames)), frames, 1)[0])
        for other, _, theirs, clearer in sorted(parts, key=lambda p: -p[3]):
            pace = float(np.polyfit(np.arange(len(theirs)), theirs, 1)[0])
            if clearer <= lean or abs(pace / gap - 1) > 0.01 or abs(first - other) > 1.5 * size:
                continue
            apart = first + frames[0] - other - theirs[-1] if other < first else other + theirs[0] - first - frames[-1]
            between = abs(apart / ((pace + gap) / 2) % 1 - 0.5)  # 0 when half a beat off, 0.5 when they line up
            if between > 0.3:
                lean = clearer
            elif between < 0.2:
                frames = np.r_[frames[0] - gap / 2, frames + gap / 2].round().astype(int)
                frames = frames[(frames >= 0) & (frames < len(e))]
                lean = clearer if lean < CLEAR else 1.0  # two clear parts that disagree leave it open
            break
        out.sure = out.sure and lean >= CLEAR
        snapped = [max(0, f - 3) + int(e[max(0, f - 3):f + 4].argmax()) for f in frames]
        step = np.median(np.diff(snapped))
        while len(snapped) > 6 and (abs(snapped[1] - snapped[0] - step) > 0.12 * step or e[snapped[0]] < 0.1 * e.max()):
            snapped.pop(0)  # the ends can be guesses, before the music starts or after it stops
        while len(snapped) > 6 and (abs(snapped[-1] - snapped[-2] - step) > 0.12 * step or e[snapped[-1]] < 0.1 * e.max()):
            snapped.pop()
        out.beats += [float((f + first) * HOP / SR + offset) for f in snapped]
        tempos.append(60 / (np.polyfit(np.arange(len(snapped)), snapped, 1)[0] * HOP / SR))
    if tempos:
        out.bpm = float(np.median(tempos))


def _grid(hits: list[tuple[float, float]], env: np.ndarray, rms: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Beats as frames and how clearly they lead the steps between them, or None if the hits sit on no even grid.

    Beat finders guess a tempo from how the loudness repeats, and take 150 a minute for 100 when the snare only comes
    every other beat, as in trap. The hits themselves leave less room: find the finest step they share, then how many
    steps make a beat, then which step the beat falls on.
    """
    if len(hits) < 8:
        return None
    t, strength = np.array(hits).T
    w = np.sqrt(strength)
    w = w / w.sum()

    def fit(step):
        """How much of the hits is on the grid, above what chance would put there, and where the grid starts."""
        start = np.arange(0, step, 0.005)[:, None]
        off = np.abs((t[None] - start + step / 2) % step - step / 2)
        on = np.maximum(0, 1 - (off / 0.03) ** 2) @ w
        chance = min(0.9, 0.04 / step)
        return (float(on.max()) - chance) / (1 - chance), float(start[on.argmax(), 0])

    steps = np.geomspace(0.085, 1.0, 1700)
    fits = np.array([fit(s)[0] for s in steps])
    if fits.max() < 0.35:
        return None
    good = np.flatnonzero(fits >= 0.8 * fits.max())  # half the step always fits too, so take the longest
    best = good[-1]
    near = np.abs(steps / steps[best] - 1) < 0.01
    step = float(steps[near][fits[near].argmax()])
    start = fit(step)[1]

    # How hard each step is hit: how sudden it is, plus the jump in plain loudness, which tells a kick from a hi-hat.
    count = int((len(env) * HOP / SR - start) / step) + 1
    at = np.round((start + np.arange(count) * step) * SR / HOP).astype(int)
    at = at[at < min(len(env), len(rms)) - 1]
    jump = np.array([max(0.0, float(rms[i:i + 5].max() - rms[max(0, i - 5):i + 1].min())) for i in at])
    sudden = np.array([env[max(0, i - 3):i + 4].max() for i in at])
    loud = sudden / max(1e-9, sudden.mean()) + np.sqrt(jump) / max(1e-9, np.sqrt(jump).mean())
    if len(loud) < 12:
        return None

    def again(k):
        """How well the pattern repeats k steps later."""
        x = loud - loud.mean()
        return float((x[k:] * x[:-k]).sum() / len(x[k:]) / max(1e-9, (x * x).mean())) if len(x) > 1.5 * k else -1.0

    def lead(k):
        """The step of every k that is hit hardest, and by how much."""
        each = np.array([loud[i::k].mean() for i in range(k)])
        return int(each.argmax()), float(each.max() / max(1e-9, each.mean()))

    threes = 3 * step < 1.05 and max(again(6), again(12)) > max(again(4), again(8), again(16)) + 0.15  # swing and triplets
    sizes = [k for k in ((3, 6) if threes else (1, 2, 4, 8)) if 0.31 < k * step < 1.05]
    if not sizes:
        return None
    k = sizes[0]
    if k == 1 and len(sizes) > 1 and lead(2)[1] > 1.12:  # every other step is only a hat
        k = 2
    each = np.sort([loud[i::k].mean() for i in range(k)])
    return at[lead(k)[0]::k], float(each[-1] / max(1e-9, each[-2])) if k > 1 else 2.0


def _repeats(env: np.ndarray, period: float) -> float:
    """How well the hits line up with themselves 1, 2 and 4 beats later. Music scores 0.3 and up, talking under 0.2."""
    e = env - env.mean()
    size = 2 * len(e)
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, size)) ** 2)[: len(e)]
    if ac[0] <= 0:
        return 0.0
    return float(np.mean([ac[max(1, int(k * period) - 3):int(k * period) + 4].max(initial=0) for k in (1, 2, 4)]) / ac[0])


def _changes(librosa, y: np.ndarray, offset: float) -> list[float]:
    """Moments the music turns into something different: compares the 3 s before with the 3 s after."""
    hop = SR // 4
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=32, n_fft=2048, hop_length=hop)
    f = librosa.power_to_db(mel, ref=np.max, top_db=70)
    n = f.shape[1]
    k = 12
    score = np.zeros(n)
    for i in range(4, n - 4):
        a, b = f[:, max(0, i - k):i], f[:, i:i + k]
        score[i] = np.abs(a.mean(1) - b.mean(1)).mean() / (4 + (a.std(1) + b.std(1)).mean() / 2)
    out = []
    for i in np.argsort(-score):
        if score[i] < 1.0 or len(out) >= 20:
            break
        if all(abs(i - j) > 16 for j in out):
            out.append(int(i))
    return sorted(float(i * hop / SR + offset) for i in out)


_model = None


def speech(m: Media, start: float = 0.0, end: float | None = None) -> list[tuple[float, float, str]]:
    """(start, end, words) for each spoken phrase."""
    global _model
    y = audio(m, start, end, sr=16000)
    if len(y) < 8000 or np.abs(y).max() < 0.003:
        return []
    from faster_whisper import WhisperModel

    if _model is None:
        _model = WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=8)
    parts, _ = _model.transcribe(y, vad_filter=True, beam_size=1, condition_on_previous_text=False)
    return [(p.start + start, min(p.end + start, m.duration), p.text.strip()) for p in parts if p.no_speech_prob < 0.7 and p.text.strip()]


def load() -> None:
    """Loads and warms up every sound library now. On Windows they hang or crash if that first happens in a running server."""
    import faster_whisper  # noqa: F401
    import librosa
    import onnxruntime  # noqa: F401
    import scipy.fft
    import scipy.interpolate
    import scipy.ndimage
    import scipy.signal
    import scipy.stats  # noqa: F401

    t = np.arange(8 * SR) % (SR // 2)
    analyse((np.sin(t / 3) * np.exp(-t / 300)).astype(np.float32))
    env = np.tile(np.r_[1.0, np.zeros(49)], 16).astype(np.float32)
    librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP, units="frames")  # a steady beat never gets this far
