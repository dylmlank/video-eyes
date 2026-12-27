import io
import itertools
import re

import cv2
import numpy as np
import pytest
from PIL import Image

import clips
from video_eyes import viewer
from video_eyes.media import VideoError


def size(r):
    return sum(len(p) for p in r.pictures)


def test_skim_reports_the_facts(shots):
    r = viewer.skim(str(shots))
    assert "1.50" in r.text and "3.00" in r.text and "cut" in r.text.lower()
    assert "What this pass covered" in r.text and "could have missed" in r.text
    assert len(r.pictures) == 2 and size(r) < 700_000


def test_watch_shows_motion_and_sound_together(shots):
    r = viewer.watch(str(shots), 1.2, 2.6)
    assert re.search(r"1\.50\d* +CUT", r.text)
    assert "moves right" in r.text and "sound hit" in r.text
    assert "What this pass covered" in r.text
    assert size(r) < 700_000
    assert all(max(Image.open(io.BytesIO(p)).size) <= 1568 for p in r.pictures)


def test_watch_puts_more_frames_where_more_happens(tmp_path):
    f = itertools.chain(clips.pan(0, n=300), clips.pan(10, n=30), clips.pan(0, n=300, start=(590, 200)))
    p = clips.write(tmp_path / "b.mp4", f)
    t = np.array(viewer.pick_times(str(p), 0, 21))
    busy = ((t >= 10) & (t < 11)).sum() / 1.0
    calm = (t < 9).sum() / 9.0
    assert busy > 3 * calm and len(t) <= viewer.MAX_FRAMES


def test_watch_zoomed_into_part_of_the_picture(shots):
    r = viewer.watch(str(shots), 0.2, 0.8, region="0,0.25,0.5,0.5")
    assert "zoomed into" in r.text


def test_look_and_listen(shots):
    r = viewer.look(str(shots), 2.0, count=2)
    assert len(r.pictures) == 1 and size(r) < 700_000
    r = viewer.listen(str(shots), 0, 4.5)
    assert "hit" in r.text and len(r.pictures) == 1


def test_silent_and_vertical(tmp_path):
    f = [cv2.rotate(x, cv2.ROTATE_90_CLOCKWISE) for x in clips.pan(3, n=60)]
    p = clips.write(tmp_path / "v.mp4", f)
    for r in (viewer.skim(str(p)), viewer.watch(str(p), 0, 1)):
        assert "no sound track" in r.text and size(r) < 700_000
    assert "no sound" in viewer.listen(str(p), 0, 1).text.lower()


@pytest.mark.parametrize("call", [
    lambda s: viewer.watch(s, 3, 2), lambda s: viewer.watch(s, 50, 60), lambda s: viewer.look(s, 99),
    lambda s: viewer.watch(s, 0, 1, region="banana"), lambda s: viewer.watch(s, 0, 1, region="0.9,0,0.5,1")])
def test_bad_requests_explain_themselves(shots, call):
    with pytest.raises(VideoError):
        call(str(shots))


def test_cut_against_beat_is_measured(tmp_path):
    # Beats every 0.5 s; the cut comes 0.1 s after the beat at 5.0.
    a, b = clips.texture(1), clips.texture(2)
    p = clips.write(tmp_path / "late.mp4", (a if i < 153 else b for i in range(300)),
                    audio=clips.clicks(10, np.arange(0, 10, 0.5)))
    line = next(x for x in viewer.skim(str(p)).text.splitlines() if "beat" in x and "5.10" in x)
    assert "late" in line and 0.07 <= float(re.search(r"([\d.]+) s late", line)[1]) <= 0.13


def test_ten_minute_skim_stays_cheap(tmp_path):
    bgs = [clips.texture(i) for i in range(40)]
    f = (clips.ball(bgs[i // 150], 60 + (i % 150) * 3.4, 180) for i in range(6000))
    p = clips.write(tmp_path / "ten.mp4", f, fps=10, audio=clips.clicks(600, np.arange(0, 600, 0.5)))
    r = viewer.skim(str(p))
    assert viewer.tokens(r) < 40_000 and size(r) < 700_000


def test_cut_label_sits_on_the_first_frame_of_the_new_shot(shots, monkeypatch):
    seen = []
    real = viewer.sheet.sheet
    monkeypatch.setattr(viewer.sheet, "sheet", lambda cells: seen.extend(cells) or real(cells))
    viewer.watch(str(shots), 1.23, 1.83)
    i = next(i for i, c in enumerate(seen) if any(n[0] == "CUT" for n in c.notes))
    colour = lambda c: int(c.picture.mean(axis=(0, 1)).argmax())  # noqa: E731
    assert colour(seen[i - 1]) == 0 and colour(seen[i]) == 1


@pytest.mark.parametrize("ext", ["mov", "mkv", "webm", "avi", "gif"])
def test_same_cuts_and_sound_marks_in_every_format(shots, tmp_path, ext):
    from video_eyes import media, motion, sound
    want = media.open_source(str(shots))
    got = media.open_source(str(clips.convert(shots, tmp_path / f"a.{ext}")))
    assert motion.scan(got).cuts == pytest.approx(motion.scan(want).cuts, abs=0.1)
    if ext != "gif":
        a, b = (sound.analyse(media.audio(x)).hits_at() for x in (want, got))
        assert b == pytest.approx(a, abs=0.1)


def shown(tmp_path, frames):
    return viewer.watch(str(clips.write(tmp_path / "c.mp4", frames)), 0, 9).text


def test_a_slow_start_is_speeding_up_not_turning(tmp_path):
    text = shown(tmp_path, clips.still_with(lambda i: (40 + 560 * (i / 119) ** 2.2, 165), n=120))
    assert "TURN" not in text and "speeds up" in text
    assert not re.search(r" A at .* (up|down|left) ", text)
    assert all(float(v) < 0.3 for v in re.findall(r"^  0\.\d+ .* right ([\d.]+)$", text, re.M))


def test_ease_in_and_out_is_described(tmp_path):
    ease = lambda u: u ** 3 * (u * (6 * u - 15) + 10)  # noqa: E731
    text = shown(tmp_path, clips.still_with(lambda i: (60 + 520 * ease(i / 59), 165), n=60))
    assert "speeds up then slows down" in text


def test_a_pause_is_one_thing_that_stops_and_goes(tmp_path):
    path = lambda i: (60 + 6 * min(i, 35) + 6 * max(0, i - 60), 120)  # noqa: E731
    text = shown(tmp_path, clips.still_with(path, n=100))
    assert "B (blue)" not in text
    stop, go = (float(re.search(rf"([\d.]+)  {k}", text)[1]) for k in ("STOP", "GO"))
    assert stop == pytest.approx(35 / 30, abs=0.1) and go == pytest.approx(60 / 30, abs=0.1)
    assert "steady speed" in text and "resting" in text


def test_a_steady_thing_has_no_stops(tmp_path):
    text = shown(tmp_path, clips.still_with(lambda i: (60 + 4 * i, 165), n=100))
    assert "STOP" not in text and "steady speed" in text


def test_a_spinning_wheel_is_mentioned_and_has_no_turns(tmp_path):
    def wheel():
        bg = clips.texture(4)
        for i in range(90):
            f = bg.copy()
            cv2.circle(f, (170, 180), 90, (60, 60, 60), -1, cv2.LINE_AA)
            for k in range(3):
                a = 2 * np.pi * (i / 30 + k / 3)
                cv2.line(f, (170, 180), (int(170 + 85 * np.cos(a)), int(180 + 85 * np.sin(a))), (240, 240, 240) if k else (50, 50, 230), 9)
            yield clips.ball(f, 330 + 260 * np.clip((i - 45) / 10, 0, 1), 80)
    text = shown(tmp_path, wheel())
    spot = re.search(r"MOVING IN PLACE.*\nat \((.*?),(.*?)\).*, ([\d.]+)-([\d.]+) s", text)
    assert spot and [float(v) for v in spot.groups()] == pytest.approx([170 / 640, 0.5, 0, 3], abs=0.1)
    assert "TURN" not in text
    assert "moves right" in text


def test_sliding_with_the_camera_is_explained(tmp_path):
    text = shown(tmp_path, clips.pan(4))
    assert "standing still in the scene" in text


def test_a_slow_drift_of_the_camera_is_not_called_still(tmp_path):
    text = shown(tmp_path, clips.pan(0.5, n=90))
    assert re.search(r"CAMERA: .*slow drift (left|right)", text)


def test_skim_suggests_the_subject_even_if_the_camera_moves_more_later(tmp_path):
    def frames():
        big = clips.texture(6, clips.W + 1200, clips.H)
        for i in range(210):
            x = int(24 * max(0, min(i, 170) - 120))
            f = big[:, x:x + clips.W]
            yield clips.ball(f, 200 + 70 * np.sin(np.clip(i - 40, 0, 30) / 30 * 2 * np.pi), 200) if i < 120 else f
    text = viewer.skim(str(clips.write(tmp_path / "c.mp4", frames()))).text
    spans = [(float(a), float(b)) for a, b in re.findall(r"watch\(([\d.]+), ([\d.]+)\)", text)]
    assert any(a < 1.8 < b for a, b in spans) and any(a < 5 < b for a, b in spans), spans


def test_skim_claims_no_direction_when_things_move_opposite_ways(tmp_path):
    def frames():
        bg = clips.texture(7)
        for i in range(60):
            yield clips.ball(clips.ball(bg, 60 + 3.5 * i, 180), 580 - 3.5 * i, 180)
    text = viewer.skim(str(clips.write(tmp_path / "c.mp4", frames()))).text
    assert "different ways" in text and "moves right" not in text and "moves left" not in text


def test_a_cut_with_no_beat_near_is_said_so():
    from types import SimpleNamespace as N
    lines = viewer._sync(N(cuts=[2.0, 9.0], flashes=[]), N(beats=[1.5, 2.0, 2.5], sure=True, hits_at=lambda: [2.0]), 30)
    assert "right on" in lines[0] and "9.00" in lines[1] and "no beat" in lines[1]


def test_an_unmeasurable_camera_is_called_unclear(tmp_path):
    path = clips.write(tmp_path / "c.mp4", clips.still_with(lambda i: (60 + 5 * i, 165), n=60, flat=True))
    assert "camera unclear" in viewer.skim(str(path)).text and "camera still" not in viewer.watch(str(path), 0, 2).text


def test_a_frozen_picture_has_a_still_camera(tmp_path):
    text = viewer.skim(str(clips.write(tmp_path / "c.mp4", [clips.texture(2)] * 60))).text
    assert "camera still; little else measured moving" in text


def test_a_steady_dash_that_ends_is_not_slowing_down(tmp_path):
    text = shown(tmp_path, clips.still_with(lambda i: (100 + 25 * np.clip(i - 20.4, 0, 14.3), 165), n=60))
    assert "steady speed" in text


def cut_short(tmp_path, kind, keep=0.4):
    """A 6 s recording that lost its end but still states its full length, as when a disk fills up."""
    bgs = [clips.texture(i) for i in range(4)]
    f = clips.write(tmp_path / "whole.mp4", (clips.ball(bgs[i // 45], 40 + 3 * i, 180) for i in range(180)), audio=clips.clicks(6, [1, 2, 5]))
    out = tmp_path / f"part.{kind}"
    if kind == "mkv":
        clips.convert(f, out)
    else:  # a fragmented mp4 with an index of its pieces, as streaming recorders write
        clips.convert(f, out, "-c", "copy", "-movflags", "+frag_keyframe+global_sidx")
    out.write_bytes(out.read_bytes()[: int(out.stat().st_size * keep)])
    return str(out)


@pytest.mark.parametrize("kind", ["mkv", "mp4"])
def test_a_file_that_lost_its_end_says_where_the_picture_stops(tmp_path, kind):
    f = cut_short(tmp_path, kind)
    from video_eyes import media
    m = media.open_source(f)
    last = max(t for t, _ in media.frames(m, 30))
    assert 1 < last < 4 and m.duration > 5
    for text in (viewer.skim(f).text, viewer.watch(f, last - 0.6, 5.5).text):
        stop = re.search(r"PICTURE STOPS at ([\d.]+) s of ([\d.]+)", text)
        assert stop and float(stop[1]) == pytest.approx(last, abs=0.1) and float(stop[2]) == pytest.approx(6, abs=0.1)
        assert "whole video" not in text and "frames. Call again" not in text
    with pytest.raises(viewer.VideoError, match="no picture"):
        viewer.watch(f, last + 0.5, 5.5)


def test_damaged_frames_are_warned_about(tmp_path, shots):
    f = clips.convert(shots, tmp_path / "a.mkv")
    assert "DAMAGED" not in viewer.skim(str(f)).text
    data = bytearray(f.read_bytes())
    for at in range(len(data) // 4, len(data) * 3 // 4, len(data) // 40):
        data[at:at + 20] = bytes(20)
    bad = tmp_path / "bad.mkv"
    bad.write_bytes(data)
    assert "DAMAGED" in viewer.skim(str(bad)).text and "DAMAGED" in viewer.watch(str(bad), 0, 4).text


def test_a_cut_far_from_the_beat_names_the_sound_it_lands_on():
    from types import SimpleNamespace as N
    snd = N(beats=[1.0, 1.7, 2.4], sure=True, hits_at=lambda: [1.0, 1.35, 1.7])
    [line] = viewer._sync(N(cuts=[1.35], flashes=[]), snd, 30)  # half way between beats that were read at half speed
    assert "right on the sound hit at 1.35" in line and "no beat" not in line


def test_a_ball_easing_to_a_stop_is_not_also_moving_in_place(tmp_path):
    x = lambda i: 60 + 500 * (1 - (1 - min(i, 70) / 70) ** 2)  # noqa: E731
    text = shown(tmp_path, clips.still_with(lambda i: (x(i), 180), n=90))
    assert "slows down" in text and "MOVING IN PLACE" not in text


def test_a_pan_behind_a_scoreboard_is_not_called_still(tmp_path):
    from test_motion import behind
    for dx in (1, 4):
        f = str(clips.write(tmp_path / f"p{dx}.mp4", behind("panel", dx, n=60)))
        for text in (viewer.skim(f).text, viewer.watch(f, 0, 2).text):
            assert "camera still" not in text and "camera moves right" in text
        assert "HOLDS ITS PLACE" in text


def test_repeated_frames_do_not_read_as_a_still_camera(tmp_path):
    frames = [f for f in clips.pan(6, n=40) for _ in range(2)]  # a 15 a second picture recorded at 30
    f = str(clips.write(tmp_path / "r.mp4", frames))
    text = viewer.watch(f, 0.5, 2).text
    assert "camera still" not in text and re.findall(r"camera moves right (0\.1[2-6])", text)


def test_very_busy_pictures_still_fit_the_limit():
    from PIL import Image
    noise = np.random.default_rng(0)
    r = viewer._finish("x", [Image.fromarray(noise.integers(0, 255, (1100, 1500, 3), np.uint8)) for _ in range(4)])
    assert size(r) <= viewer.MAX_BYTES


def test_an_unchanging_soft_picture_has_a_still_camera(tmp_path):
    soft = cv2.GaussianBlur(clips.texture(3), (0, 0), 40)
    soft = cv2.normalize(soft, None, 20, 230, cv2.NORM_MINMAX)
    cv2.putText(soft, "A caption", (250, 330), 0, 0.6, (255, 255, 255), 2)
    text = viewer.skim(str(clips.write(tmp_path / "s.mp4", [soft] * 60))).text
    assert "camera still" in text


def test_background_behind_a_swaying_camera_does_not_hold_its_place(tmp_path):
    big = clips.texture(12, clips.W + 100, clips.H + 100)
    sway = (cv2.getRectSubPix(big, (clips.W, clips.H), (clips.W / 2 + 50 + 3 * np.sin(i / 3), clips.H / 2 + 50)) for i in range(60))
    assert "HOLDS ITS PLACE" not in shown(tmp_path, sway)


def test_a_cut_right_on_a_hit_is_not_called_off_beat():
    from types import SimpleNamespace as N
    [line] = viewer._sync(N(cuts=[1.35], flashes=[]), N(beats=[1.0, 1.55, 2.1], sure=True, hits_at=lambda: [1.0, 1.35, 1.55]), 30)
    assert "right on the sound hit at 1.35" in line and "early" not in line and "late" not in line


def test_a_stretch_too_wild_to_list_cuts_in_is_said_so(tmp_path):
    big, r = clips.texture(77, 2600, 1500), np.random.default_rng(3)
    at = np.cumsum(r.normal(0, 90, (90, 2)), axis=0) % (1500, 900)
    f = str(clips.write(tmp_path / "w.mp4", (big[int(y):int(y) + clips.H, int(x):int(x) + clips.W] for x, y in at)))
    for text in (viewer.skim(f).text, viewer.watch(f, 0, 3).text):
        assert "TOO FAST TO TELL CUTS" in text


def test_cuts_are_not_judged_against_a_guessed_beat():
    from types import SimpleNamespace as N
    snd = N(beats=[1.0, 1.4, 1.8], sure=False, hits_at=lambda: [1.0, 1.6, 1.8])
    [line] = viewer._sync(N(cuts=[1.52], flashes=[]), snd, 30)
    assert "0.08 s early for the sound hit at 1.60" in line and "beat" not in line


def test_flashes_and_half_beats_are_compared_with_the_sound():
    from types import SimpleNamespace as N
    beats = [1.0, 1.4, 1.8, 2.2]
    lines = viewer._sync(N(cuts=[1.6], flashes=[(2.2, 0.07)]), N(beats=beats, sure=True, hits_at=lambda: beats), 30)
    assert "halfway between the beats at 1.40 and 1.80" in lines[0] and "late" not in lines[0] and "early" not in lines[0]
    assert "flash or cutaway is right on the beat at 2.20" in lines[1]


def test_hits_are_not_labelled_on_the_beat_when_it_is_a_guess(tmp_path, monkeypatch):
    p = str(clips.write(tmp_path / "g.mp4", clips.pan(4, n=120), audio=clips.clicks(4, np.arange(0.2, 4, 0.4))))
    real = viewer.sound.analyse
    assert "on the beat" in viewer.watch(p, 0, 3).text

    def guess(*a, **k):
        s = real(*a, **k)
        s.sure = False
        return s
    monkeypatch.setattr(viewer.sound, "analyse", guess)
    viewer._whole.cache_clear() if hasattr(viewer._whole, "cache_clear") else None
    q = str(clips.write(tmp_path / "h.mp4", clips.pan(4, n=120), audio=clips.clicks(4, np.arange(0.2, 4, 0.4))))
    assert "on the beat" not in viewer.watch(q, 0, 3).text
