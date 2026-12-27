import numpy as np
import pytest

import clips
from video_eyes import media, sound


def near(found, wanted, tol=0.1):
    return all(any(abs(f - w) <= tol for f in found) for w in wanted)


def test_hits(shots):
    s = sound.analyse(media.audio(media.open_source(str(shots))))
    assert near(s.hits_at(), clips.HITS, 0.05) and len(s.hits) == len(clips.HITS)


@pytest.mark.parametrize("bpm", [90, 128, 150])
def test_beats(bpm):
    times = np.arange(0.4, 20, 60 / bpm)
    s = sound.analyse(clips.clicks(20, times))
    assert s.bpm == pytest.approx(bpm, rel=0.03)
    assert near(s.beats, times[2:-2]) and near(times, s.beats)


def test_silence_and_music_change():
    t = np.arange(8 * clips.SR) / clips.SR
    low = 0.2 * np.sign(np.sin(2 * np.pi * 110 * t))
    high = 0.4 * np.sin(2 * np.pi * 1760 * t) * (1 + np.sin(2 * np.pi * 8 * t)) / 2
    s = sound.analyse(np.concatenate([low, high, np.zeros(2 * clips.SR), low]).astype(np.float32))
    assert near([c for c in s.changes], [8.0], 0.5)
    assert len(s.silences) == 1 and s.silences[0] == pytest.approx((16.0, 18.0), abs=0.1)


def test_no_sound_at_all():
    for a in (np.zeros(0, np.float32), np.zeros(clips.SR * 3, np.float32), np.zeros(100, np.float32)):
        s = sound.analyse(a)
        assert s.hits == [] and s.beats == [] and s.bpm is None


def test_steady_tone_has_no_beat():
    t = np.arange(10 * clips.SR) / clips.SR
    assert sound.analyse((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)).bpm is None


def test_offset_moves_everything(shots):
    s = sound.analyse(media.audio(media.open_source(str(shots)), 1.0), offset=1.0)
    assert near(s.hits_at(), clips.HITS[1:], 0.05)


def test_scattered_hits_are_not_a_beat():
    times = np.cumsum(np.random.default_rng(4).uniform(0.12, 0.9, 40))
    assert sound.analyse(clips.clicks(22, times[times < 21])).bpm is None


def test_speech_never_runs_past_the_end(monkeypatch, shots):
    from types import SimpleNamespace as N
    m = media.open_source(str(shots))
    part = N(start=1.0, end=99.0, text=" hey ", no_speech_prob=0.1)
    monkeypatch.setattr(sound, "_model", N(transcribe=lambda *a, **k: ([part], None)))
    assert sound.speech(m, 0.5) == [(1.5, pytest.approx(m.duration), "hey")]


def drums(kind, bpm, seconds=18, start=0.4):
    """A drum loop and the times of its beats."""
    r, beat = np.random.default_rng(int(bpm)), 60 / bpm
    y, at = np.zeros(int(seconds * clips.SR)), np.arange(start, seconds - 0.3, beat)
    u = np.arange(int(0.18 * clips.SR)) / clips.SR
    kick = 0.7 * np.sin(2 * np.pi * (50 * u + 1 - np.exp(-u * 30))) * np.exp(-u * 18)
    snare, hat = 0.3 * r.normal(size=len(u)) * np.exp(-u * 25), 0.08 * r.normal(size=900) * np.exp(-np.arange(900) / 245)

    def put(t, s):
        i = int(t * clips.SR)
        n = min(len(s), len(y) - i)
        y[i:i + n] += s[:n]
    for k, t in enumerate(at):
        if kind == "trap":  # snare on 3 only, a kick between beats 2 and 3
            [put(t, kick), put(t + 1.5 * beat, kick)] if k % 4 == 0 else put(t, snare) if k % 4 == 2 else None
        else:
            put(t, snare if k % 2 else kick)
        put(t, hat)
        put(t + beat * (2 / 3 if kind == "swing" else 1 / 2), hat)
    return (y + 0.05 * np.sign(np.sin(2 * np.pi * 110 * np.arange(len(y)) / clips.SR))).astype(np.float32), at


@pytest.mark.parametrize("kind,bpm", [("trap", b) for b in (140, 150, 160, 172, 180)] + [("rock", b) for b in (86, 120, 172)] + [("swing", 100), ("swing", 132)])
def test_beats_are_found_whatever_the_drum_pattern(kind, bpm):
    y, at = drums(kind, bpm)
    s = sound.analyse(y)
    assert s.bpm == pytest.approx(bpm, rel=0.02)
    assert np.mean([min(abs(t - b) for b in s.beats) < 0.05 for t in at[1:-1]]) > 0.95
    assert np.mean([min(abs(t - b) for b in at) < 0.05 for t in s.beats]) > 0.95


def test_a_song_keeps_its_beat_when_one_part_leans_on_the_off_beat():
    y, at = drums("rock", 150, 40)
    for t in at[(at > 21) & (at < 38)]:  # loud stabs between the beats for the second half
        i = int((t + 0.2) * clips.SR)
        y[i:i + 2000] += (0.6 * np.sin(np.arange(2000) / 9) * np.exp(-np.arange(2000) / 500)).astype(np.float32)
    s = sound.analyse(y)
    assert np.mean([min(abs(t - b) for b in s.beats) < 0.05 for t in at[1:-1]]) > 0.95 or not s.sure


def test_a_pattern_that_fits_two_ways_is_called_a_guess():
    step, y = 60 / 140 / 4, np.zeros(20 * clips.SR, np.float32)
    hit = (0.6 * np.sin(np.arange(3000) / 40) * np.exp(-np.arange(3000) / 700)).astype(np.float32)
    for bar in range(11):
        for k in (0, 6, 8, 14):  # the same shape again half a bar later, two hits on and two off
            i = int((0.3 + (bar * 16 + k) * step) * clips.SR)
            y[i:i + 3000] += hit
    s = sound.analyse(y)
    assert s.beats and not s.sure
    assert sound.analyse(drums("rock", 120)[0]).sure and sound.analyse(drums("trap", 150)[0]).sure


def test_loading_warms_up_the_loose_beat_finder_too(monkeypatch):
    # Its first use compiles code, which crashes the server on Windows if that happens in a background thread.
    import librosa
    calls, real = [], librosa.beat.beat_track
    monkeypatch.setattr(librosa.beat, "beat_track", lambda **k: calls.append(len(real(**k)[1])) or real(**k))
    sound.load()
    assert calls and calls[0] > 2
