import subprocess

import numpy as np
import pytest

import clips
from video_eyes import media


@pytest.mark.parametrize("ext", ["mp4", "mov", "mkv", "webm", "avi", "gif"])
def test_every_format_opens_with_same_length_and_picture(shots, tmp_path, ext):
    f = shots if ext == "mp4" else clips.convert(shots, tmp_path / f"a.{ext}")
    m = media.open_source(str(f))
    assert m.duration == pytest.approx(4.5, abs=0.1)
    assert (m.width, m.height) == (640, 360)
    assert m.has_audio == (ext != "gif")
    got = list(media.frames(m, fps=10, width=320))
    assert len(got) == pytest.approx(45, abs=1)
    assert got[0][1].shape == (180, 320, 3)
    assert got[20][0] == pytest.approx(2.0)
    assert got[20][1].mean(axis=(0, 1)).argmax() == 1  # the green shot


def test_rotated_phone_video_is_upright(shots, tmp_path):
    f = tmp_path / "r.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", str(shots), "-c", "copy", str(f)], check=True)
    m = media.open_source(str(f))
    assert (m.width, m.height) == (360, 640)
    assert next(iter(media.frames(m, fps=5, width=180)))[1].shape == (320, 180, 3)


def test_variable_frame_rate_keeps_true_times(shots, tmp_path):
    # Drop most frames of the middle shot: a frame counter would drift, real time must not.
    f = clips.convert(shots, tmp_path / "v.mp4", "-vf", "select='not(between(t,1.6,2.9))+not(mod(n,9))'", "-fps_mode", "vfr")
    m = media.open_source(str(f))
    dom = {round(t, 1): int(i.mean(axis=(0, 1)).argmax()) for t, i in media.frames(m, fps=10, width=160)}
    assert dom[1.3] == 0 and dom[1.7] == 1 and dom[2.8] == 1 and dom[3.2] == 2


def test_part_of_a_video(shots):
    m = media.open_source(str(shots))
    got = list(media.frames(m, fps=30, start=1.4, end=1.7, width=160))
    assert got[0][0] == pytest.approx(1.4)
    assert got[-1][0] < 1.7
    change = next(t for t, i in got if i.mean(axis=(0, 1)).argmax() == 1)
    assert change == pytest.approx(1.5, abs=0.04)


def test_sound_and_silent(shots, tmp_path):
    a = media.audio(media.open_source(str(shots)))
    assert len(a) / media.SR == pytest.approx(4.5, abs=0.1) and np.abs(a).max() > 0.3
    m = media.open_source(str(clips.convert(shots, tmp_path / "s.mp4", "-an")))
    assert not m.has_audio and len(media.audio(m)) == 0


def test_bad_files_give_clear_errors(shots, tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video" * 500)
    sound = clips.convert(shots, tmp_path / "sound.wav", "-vn")
    for src, words in [(junk, "read"), (sound, "no picture"), (tmp_path / "gone.mp4", "find"), (tmp_path, "folder")]:
        with pytest.raises(media.VideoError, match=words):
            media.open_source(str(src))


def test_cut_off_file_still_plays_what_is_there(shots, tmp_path):
    ts = clips.convert(shots, tmp_path / "whole.ts")
    f = tmp_path / "part.ts"
    f.write_bytes(ts.read_bytes()[: ts.stat().st_size // 2])
    got = list(media.frames(media.open_source(str(f)), fps=10, width=160))
    assert 5 < len(got) < 45
