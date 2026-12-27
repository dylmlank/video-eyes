import cv2
import numpy as np
import pytest

import clips
from video_eyes import media, motion


def scan(tmp_path, frames, **kw):
    return motion.scan(media.open_source(str(clips.write(tmp_path / "c.mp4", frames))), **kw)


def mid(values):
    return float(np.median(values))


def test_cuts(shots):
    s = motion.scan(media.open_source(str(shots)))
    assert s.cuts == pytest.approx([1.5, 3.0], abs=0.05)
    assert s.flashes == []


def test_short_flash_is_a_flash_not_a_cut(tmp_path):
    f = list(clips.pan(1, n=60))
    f[30] = f[31] = np.full_like(f[0], 250)
    s = scan(tmp_path, f)
    assert s.cuts == []
    assert [t for t, _ in s.flashes] == pytest.approx([1.0], abs=0.05)
    assert s.flashes[0][1] == pytest.approx(2 / 30, abs=0.02)


@pytest.mark.parametrize("step", [3, 8, 24])
def test_subject_direction_and_speed(tmp_path, step):
    n = min(45, 560 // step)
    s = scan(tmp_path, clips.still_with(lambda i: (40 + step * i, 180), n=n), every=1)
    sub = [x.subject for x in s.steps if x.subject]
    assert len(sub) > 0.7 * len(s.steps)
    assert mid([b.vx for b in sub]) == pytest.approx(step * 30 / 640, rel=0.25)
    assert abs(mid([b.vy for b in sub])) < 0.05
    assert max(abs(x.pan) for x in s.steps) < 0.03


@pytest.mark.parametrize("dx,dy", [(4, 0), (-4, 0), (0, 3), (30, 0)])
def test_camera_pan_is_not_a_subject(tmp_path, dx, dy):
    s = scan(tmp_path, clips.pan(dx, dy, n=30, start=(500 if dx < 0 else 60, 200)), every=1)
    assert mid([x.pan for x in s.steps]) == pytest.approx(dx * 30 / 640, abs=0.03)
    assert mid([x.tilt for x in s.steps]) == pytest.approx(dy * 30 / 640, abs=0.03)
    assert sum(x.subject is not None for x in s.steps) <= 3
    assert s.cuts == []


@pytest.mark.parametrize("rate", [0.01, -0.008])
def test_zoom(tmp_path, rate):
    s = scan(tmp_path, clips.zoom(rate), every=1)
    assert mid([x.zoom for x in s.steps]) == pytest.approx(rate * 30, rel=0.2)


def test_subject_measured_apart_from_the_camera(tmp_path):
    # Camera pans right while the ball holds still on screen, so it is travelling right through the scene.
    s = scan(tmp_path, clips.pan(5, mover=lambda i: (320, 180)), every=1)
    assert mid([x.pan for x in s.steps]) == pytest.approx(5 * 30 / 640, abs=0.03)
    [(t0, t1, x, y)] = motion.held(s.steps)
    assert t1 - t0 > 1 and (x, y) == pytest.approx((0.5, 0.5), abs=0.05)


def test_flat_background_does_not_look_like_a_camera_move(tmp_path):
    s = scan(tmp_path, clips.still_with(lambda i: (60 + 8 * i, 180), flat=True), every=1)
    assert max(abs(x.pan) for x in s.steps) < 0.03
    assert mid([x.subject.vx for x in s.steps if x.subject]) == pytest.approx(0.375, rel=0.25)


def test_bounces_are_counted(tmp_path):
    s = scan(tmp_path, clips.still_with(clips.bounce, n=120), every=1)
    turns = sorted(t for tr in motion.tracks(s.steps) for t, kind in tr.turns() if kind == "down to up")
    assert turns == pytest.approx([(12 + 24 * k) / 30 for k in range(5)], abs=0.07)


def test_still_picture_has_no_motion(tmp_path):
    s = scan(tmp_path, clips.pan(0))
    assert all(x.energy < 0.01 for x in s.steps) and s.cuts == [] and s.bursts() == []


def test_burst_is_found(tmp_path):
    f = list(clips.pan(0, n=60)) + list(clips.pan(14, n=20)) + list(clips.pan(0, n=60, start=(300 + 14 * 19, 200)))
    b = scan(tmp_path, f).bursts()
    assert len(b) == 1
    assert b[0][0] == pytest.approx(2.0, abs=0.15) and b[0][1] == pytest.approx(2.65, abs=0.15)


def test_tangled_movement_is_not_passed_off_as_things(tmp_path):
    # Forty patches jumping about at random: nothing here can honestly be followed.
    rng = np.random.default_rng(3)
    bg = clips.texture(5)

    def frames():
        for _ in range(45):
            f = bg
            for x, y in rng.uniform((30, 30), (610, 330), (40, 2)):
                f = clips.ball(f, x, y, r=18)
            yield f
    s = scan(tmp_path, frames(), every=1)
    assert motion.tracks(s.steps, s.cuts) == []


def test_one_cut_is_reported_once(tmp_path):
    # A shot change through one odd in-between frame.
    a, b, c = (clips.texture(i, tint=t) for i, t in ((1, (1, .4, .4)), (2, (.4, 1, .4)), (3, (.4, .4, 1))))
    s = scan(tmp_path, [a] * 30 + [b] + [c] * 30)
    assert s.cuts == pytest.approx([1.0], abs=0.04)


def test_things_that_pop_in_are_events_not_movement(tmp_path):
    bg = clips.texture(6)

    def frames():
        for i in range(90):
            f = clips.ball(bg, 40 + 2 * i, 60)  # something else is moving all along
            if i >= 30:
                f = clips.ball(f, 480, 250, r=40, color=(60, 190, 60))
            if i >= 45:
                f = clips.ball(f, 300, 250, r=40, color=(50, 50, 230))
            yield f
    s = scan(tmp_path, frames(), every=1)
    assert [t for t, *_ in s.pops()] == pytest.approx([1.0, 1.5], abs=0.04)
    assert [x for _, x, *_ in s.pops()] == pytest.approx([0.75, 0.47], abs=0.04)
    assert len(motion.tracks(s.steps)) == 1


def test_no_pops_in_plain_movement(tmp_path):
    for f in (clips.pan(5, mover=lambda i: (320, 180)), clips.still_with(clips.bounce, n=60), clips.zoom(0.01)):
        assert scan(tmp_path, f, every=1).pops() == []


def test_burst_of_light_that_fades_is_not_a_cut(tmp_path):
    # An explosion: jumps to near white, then takes 0.7 s to clear while the camera drifts on.
    f = list(clips.pan(2, n=90))
    for i in range(30, 52):
        k = 1 - (i - 30) / 22
        f[i] = (f[i] * (1 - 0.9 * k) + 250 * 0.9 * k).astype(np.uint8)
    s = scan(tmp_path, f)
    assert s.cuts == []
    assert [t for t, _ in s.flashes] == pytest.approx([1.0], abs=0.05)
    assert 0.1 < s.flashes[0][1] < 0.6


def test_cut_to_a_bright_shot_is_still_a_cut(tmp_path):
    dark, light = clips.texture(1, tint=(.4, .4, .4)), clips.texture(2) // 4 + 190
    s = scan(tmp_path, [dark] * 40 + [light] * 60)
    assert s.cuts == pytest.approx([40 / 30], abs=0.04) and s.flashes == []


def test_when_everything_changes_no_single_pop_is_claimed(tmp_path):
    rng = np.random.default_rng(8)
    bg = clips.texture(5)

    def frames():
        for _ in range(40):
            f = bg
            for x, y in rng.uniform((40, 40), (600, 320), (12, 2)):
                f = clips.ball(f, x, y, r=30, color=tuple(int(c) for c in rng.integers(0, 255, 3)))
            yield f
    assert scan(tmp_path, frames(), every=1).pops() == []


@pytest.mark.parametrize("seed", [9, 21, 33])
def test_slowing_to_a_stop_is_not_turning(tmp_path, seed):
    s = scan(tmp_path, clips.still_with(lambda i: (40 + 560 * (1 - (1 - i / 119) ** 2.2), 100 + 150 * (1 - (1 - i / 119) ** 2.2)), n=120, seed=seed), every=1)
    tr = motion.tracks(s.steps)
    assert tr and [t for k in tr for t in k.turns()] == []


@pytest.mark.parametrize("cam,own", [(4.3, 6.4), (-3.1, -5.8), (2.6, 6.9)])
def test_one_ball_and_a_moving_camera_can_be_followed(tmp_path, cam, own):
    s = scan(tmp_path, clips.pan(cam, n=75, start=(300 if cam > 0 else 700, 200), mover=lambda i: (320 + (own - cam) * (i - 37), 190)), every=1)
    tr = motion.tracks(s.steps)
    assert tr and len(tr[0].points) > 45
    assert mid([x.subject.vx for x in s.steps if x.subject]) == pytest.approx(own * 30 / 640, rel=0.3)


def test_light_that_swells_then_snaps_off_is_not_a_cut(tmp_path):
    # Grows over 0.2 s, then clears in one frame, with the same scene on both sides.
    f = list(clips.pan(0.5, n=80))
    for i, k in zip(range(30, 37), (.1, .2, .35, .5, .7, .9, .9)):
        glow = np.zeros((clips.H, clips.W, 1), np.float32)
        glow[60:300, 160:480] = k
        f[i] = (f[i] * (1 - glow) + 255 * glow).astype(np.uint8)
    assert scan(tmp_path, f).cuts == []


def test_quick_insert_still_counts_as_two_cuts(tmp_path):
    a, b = clips.texture(1, tint=(1, .5, .5)), clips.texture(2, tint=(.5, 1, .5))
    s = scan(tmp_path, [a] * 30 + [b] * 10 + [a] * 30)
    assert s.cuts == pytest.approx([1.0, 4 / 3], abs=0.04)


def test_a_fading_scoreboard_is_not_a_camera_move(tmp_path):
    def frames():
        bg = cv2.GaussianBlur(clips.texture(3), (0, 0), 6)
        board = np.full_like(bg, 25)
        for y in range(40, 330, 26):
            cv2.putText(board, "PLAYER  1444  8  0  3", (40 + y % 60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
        for i in range(60):
            yield cv2.addWeighted(board, k := 0.85 * abs(np.sin(i / 60 * 2 * np.pi)), bg, 1 - k, 0)
    s = scan(tmp_path, frames(), every=1)
    assert max(np.hypot(x.pan, x.tilt) for x in s.steps) < 0.05
    assert max(abs(x.zoom) for x in s.steps) < 0.06 and max(abs(x.roll) for x in s.steps) < 6


@pytest.mark.parametrize("fps", [30, 60])
def test_a_burst_of_light_reads_the_same_at_any_frame_rate(tmp_path, fps):
    def frames():
        big = clips.texture(5, clips.W + 400, clips.H)
        for i in range(3 * fps):
            t = i / fps
            f = big[:, int(60 * t):int(60 * t) + clips.W].astype(np.float32)
            k = np.clip((t - 1) / 0.1, 0, 1) * np.clip((1.45 - t) / 0.3, 0, 1)
            spot = np.zeros((clips.H, clips.W, 1), np.float32)
            cv2.circle(spot, (320, 170), 230, 1.0, -1)
            yield np.clip(f + 330 * k * cv2.GaussianBlur(spot, (0, 0), 25)[..., None], 0, 255).astype(np.uint8)
    m = media.open_source(str(clips.write(tmp_path / "c.mp4", frames(), fps=fps)))
    s = motion.scan(m, fps=fps, every=1)
    assert not s.cuts and len(s.flashes) == 1
    assert s.flashes[0][0] == pytest.approx(1.05, abs=0.1)


@pytest.mark.parametrize("period", [11, 12, 14, 17, 21, 25])
def test_every_bounce_is_counted_at_the_right_time(tmp_path, period):
    def where(i):
        u = (i % period) / period * 2 - 1
        return 320 + 0.8 * (i - 60), 310 - 200 * (1 - u * u)
    s = scan(tmp_path, clips.still_with(where, n=130, seed=period), every=1)
    things = motion.tracks(s.steps)
    down = [t for t, w in things[0].turns() if w == "down to up"]
    assert down == pytest.approx([i / 30 for i in range(period, 128, period)], abs=0.04)
    assert s.pops(things) == []


def behind(overlay, dx, n=45, mover=None):
    """A scene sliding by dx pixels a frame (of 640) behind graphics that stay put."""
    big = clips.texture(5, 1700, 900)
    for i in range(n):
        f = cv2.getRectSubPix(big, (clips.W, clips.H), (400 + dx * i, 450))
        if overlay == "panel":
            f[100:230, 120:520] = (60, 40, 30)
            for k in range(5):
                cv2.putText(f, f"PLAYER {k}   1444  8  0  3", (130, 125 + 22 * k), 0, 0.5, (230, 230, 230), 1)
        if overlay == "corners":
            cv2.putText(f, "SCORE 12:34", (500, 30), 0, 0.6, (255, 255, 255), 2)
            cv2.putText(f, "REPLAY", (10, 350), 0, 0.6, (255, 255, 255), 2)
        if overlay == "bars":
            f[:45] = f[-45:] = 0
        yield clips.ball(f, *mover(i)) if mover else f


@pytest.mark.parametrize("overlay", ["panel", "corners", "bars"])
@pytest.mark.parametrize("dx", [1, 4, 10])
def test_fixed_graphics_do_not_hide_a_camera_move(tmp_path, overlay, dx):
    s = scan(tmp_path, behind(overlay, dx), every=1)
    assert np.mean([x.camera_known for x in s.steps]) > 0.9
    assert mid([x.pan for x in s.steps]) == pytest.approx(dx * 30 / 640, rel=0.15)
    assert not motion.tracks(s.steps, s.cuts) and not motion.in_place(s.steps, [])  # the graphics are not a moving thing
    assert dx == 1 or bool(motion.held(s.steps)) == (overlay != "bars")


@pytest.mark.parametrize("overlay", ["panel", "corners", "bars"])
def test_a_still_scene_with_graphics_stays_still(tmp_path, overlay):
    for mover in (None, lambda i: (60 + 6 * i, 290)):
        s = scan(tmp_path, behind(overlay, 0, mover=mover), every=1)
        assert all(x.camera_known and abs(x.pan) < 0.01 for x in s.steps)


def test_specks_that_jitter_are_not_a_thing():
    points = lambda p: motion.Track([(i / 30, x, y) for i, (x, y) in enumerate(p)], 0.001, misfit=[0.2] * (len(p) - 1))  # noqa: E731
    assert not points([(0.31, 0.53), (0.28, 0.52), (0.30, 0.51), (0.31, 0.52)]).believable
    assert points([(0.31, 0.53), (0.36, 0.52), (0.41, 0.52), (0.46, 0.51)]).believable


def test_a_thing_standing_still_in_a_passing_scene_is_not_moving_in_place(tmp_path):
    big = clips.texture(31, 1700, clips.H)
    for dx in (2.3, 2.8, 4.1):
        frames = (clips.ball(cv2.getRectSubPix(big, (clips.W, clips.H), (700 + dx * i, clips.H / 2)), 400 - dx * i, 190) for i in range(75))
        s = scan(tmp_path, frames, every=1)
        things = motion.tracks(s.steps, s.cuts)
        assert not things and not motion.in_place(s.steps, things)


def test_a_dash_that_ends_near_a_spinning_wheel_stays_its_own_thing():
    turn = np.random.default_rng(4).uniform(0, 2 * np.pi, 90)
    steps = []
    for i in range(90):
        a = turn[i]
        blobs = [motion.Blob(0.26 + 0.03 * np.cos(a), 0.5 + 0.05 * np.sin(a), 0.2, 0.3, 1.5 * np.cos(a), 1.5 * np.sin(a), 0.073, 1.5 * np.cos(a), 1.5 * np.sin(a))]
        if 30 <= i < 42:
            blobs.append(motion.Blob(0.89 - 0.038 * (i - 30), 0.22, 0.1, 0.1, -1.15, 0, 0.0176, -1.15, 0))
        steps.append(motion.Step(i / 30, 1 / 30, 0, 0, 0, 0, True, blobs, 16 / 9, len(blobs)))
    [dash] = [t for t in motion.tracks(steps) if t.points[0][1] > 0.8]
    assert len(dash.points) == 12


@pytest.mark.parametrize("dx", [0.7, 1.5])
def test_a_soft_picture_still_shows_the_camera_moving(tmp_path, dx):
    big = cv2.normalize(cv2.GaussianBlur(clips.texture(3, 1100, clips.H), (0, 0), 25), None, 20, 230, cv2.NORM_MINMAX)
    s = scan(tmp_path, (cv2.getRectSubPix(big, (clips.W, clips.H), (400 + dx * i, clips.H / 2)) for i in range(45)), every=1)
    known = [x.pan for x in s.steps if x.camera_known]
    assert len(known) > 0.7 * len(s.steps) and mid(known) == pytest.approx(dx * 30 / 640, rel=0.25)


def test_a_stop_is_seen_even_if_the_last_sighting_before_it_is_off():
    tr = motion.Track([(i / 30, 0.1 + 0.009 * i, 0.5) for i in range(38)] + [(38 / 30, 0.40, 0.51)]
                      + [(60 / 30 + i / 30, 0.44 + 0.009 * i, 0.5) for i in range(30)], 0.01)
    tr.steps = [(0.0, 0.0)] + [(0.009, 0.0)] * (len(tr.points) - 1)
    assert [round(t, 1) for t in tr.stops()[0]] == [1.3, 2.0]


@pytest.mark.parametrize("gap", [4, 5, 6, 8, 12])
@pytest.mark.parametrize("slide", [0, 6])
def test_quick_cuts_are_all_found(tmp_path, gap, slide):
    shots = [clips.texture(300 + i, tint=t) for i, t in enumerate([(1, .4, .4), (.4, 1, .4), (.4, .4, 1), (1, 1, .3), (.9, .4, .9), (1, 1, 1), (.4, .9, .9)] * 6)]
    n = min(150, gap * len(shots))
    s = scan(tmp_path, (np.roll(clips.ball(shots[i // gap], 60 + i * 7 % 500, 200), i * slide, axis=1) for i in range(n)))
    assert s.cuts == pytest.approx([k / 30 for k in range(gap, n, gap)], abs=0.02) and not s.busy


def test_wild_movement_is_not_cuts_and_is_admitted(tmp_path):
    big = clips.texture(77, 2600, 1500)
    r = np.random.default_rng(3)
    at = np.cumsum(r.normal(0, 90, (120, 2)), axis=0) % (1500, 900)
    s = scan(tmp_path, (big[int(y):int(y) + clips.H, int(x):int(x) + clips.W] if 30 <= i < 90 else big[:clips.H, :clips.W] for i, (x, y) in enumerate(at)))
    assert len(s.cuts) <= 3
    [(a, b)] = s.busy
    assert a == pytest.approx(1, abs=0.4) and b == pytest.approx(3, abs=0.4)


def test_a_burst_of_colour_over_a_turning_view_is_a_flash_not_a_cut(tmp_path):
    wide = clips.texture(41, clips.W * 2, clips.H, tint=(1, .6, .4)).astype(np.float32)

    def frames():
        for i in range(60):
            f = wide[:, i * 9:i * 9 + clips.W]
            glow = {30: 0.7, 31: 0.6, 32: 0.35, 33: 0.12}.get(i, 0)
            yield (f * (1 - glow) + np.array([0, 200, 255]) * glow).astype(np.uint8)
    s = scan(tmp_path, frames())
    assert not s.cuts and [t for t, _ in s.flashes] == pytest.approx([1.0], abs=0.04)


@pytest.mark.parametrize("dim", [lambda f: f * 0.25, lambda f: 110 + (f - 110) * 0.3], ids=["dark", "flat"])
def test_cuts_in_dark_and_low_contrast_footage(tmp_path, dim):
    shots, cuts = [clips.texture(500 + i) for i in range(6)], [30, 66, 90, 105, 138]
    s = scan(tmp_path, (dim(clips.ball(shots[sum(i >= c for c in cuts)], 60 + i * 4 % 500, 200).astype(float)).astype(np.uint8) for i in range(180)))
    assert s.cuts == pytest.approx([c / 30 for c in cuts], abs=0.02) and not s.flashes


@pytest.mark.parametrize("sky", [0.2, 0.5, 1.0])
@pytest.mark.parametrize("hold", [9, 18, 30])
def test_short_bright_shots_are_cuts_not_flashes(tmp_path, sky, hold):
    shots = [clips.texture(s, tint=(.5, .8, .6)) for s in range(1, 6)]
    for f in shots[1::2]:
        f[:int(clips.H * sky)] = (250, 248, 245)
    cuts = [40 + hold * k for k in range(4)]
    s = scan(tmp_path, (clips.ball(shots[sum(i >= c for c in cuts)], 60 + i * 7 % 500, 280) for i in range(cuts[-1] + 40)))
    assert s.cuts == pytest.approx([c / 30 for c in cuts], abs=0.02) and not s.flashes


@pytest.mark.parametrize("hold", [7, 10, 13, 18, 20])
@pytest.mark.parametrize("white", [0.5, 1.0])
def test_a_short_bright_shot_between_the_same_shot_is_two_cuts(tmp_path, hold, white):
    a, b = clips.texture(3), clips.texture(9, tint=(.5, .8, .6))
    b[:int(clips.H * white)] = 250
    s = scan(tmp_path, (b if 40 <= i < 40 + hold else a for i in range(110)))
    assert s.cuts == pytest.approx([40 / 30, (40 + hold) / 30], abs=0.02) and not s.flashes


def test_a_new_shot_that_opens_in_coloured_light_is_a_cut(tmp_path):
    a, b, over = clips.texture(1), clips.texture(9, tint=(.6, .7, .8)), clips.texture(5)
    f = []
    for i in range(90):
        x = (a if i < 40 else b).astype(np.float32)
        k = max(0, 1 - (i - 40) / 14) if i >= 40 else 0
        x = x * (1 - k) + np.float32((40, 90, 255)) * k
        x[clips.H // 2:] = over[clips.H // 2:]  # the same flames, frame or caption lies over both shots
        f.append(x.astype(np.uint8))
    s = scan(tmp_path, f)
    assert s.cuts == pytest.approx([40 / 30], abs=0.04) and not s.flashes


def test_a_menu_closing_over_the_same_scene_is_not_a_flash(tmp_path):
    a = clips.texture(1)
    dim = (a * 0.32).astype(np.uint8)
    bright = np.clip(a * 1.3, 0, 255).astype(np.uint8)
    fade = [(bright * k + dim * (1 - k)).astype(np.uint8) for k in np.linspace(1, 0, 8)]
    s = scan(tmp_path, [dim] * 40 + [bright] * 32 + fade + [dim] * 20)
    assert not s.flashes


@pytest.mark.parametrize("colour", [(255, 60, 200), (255, 150, 40), (60, 160, 255)], ids=["pink", "orange", "blue"])
def test_a_burst_of_coloured_light_is_a_flash_not_a_cut(tmp_path, colour):
    spot = np.zeros((clips.H, clips.W, 1), np.float32)
    cv2.circle(spot, (320, 180), 230, 1.0, -1)
    spot = cv2.GaussianBlur(spot, (0, 0), 30)[..., None]
    f = list(clips.pan(1, n=100))
    for i in range(40, 58):
        k = 0.8 * (1 - (i - 40) / 18) * spot  # real glows let some of the picture through
        f[i] = (f[i] * (1 - k) + np.float32(colour) * k).astype(np.uint8)
    s = scan(tmp_path, f)
    assert not s.cuts and [t for t, _ in s.flashes] == pytest.approx([40 / 30], abs=0.04)


def test_a_cut_during_a_burst_of_light_is_still_found(tmp_path):
    a, b = clips.texture(4).astype(float), clips.texture(8, tint=(1, .5, .5))
    glow = np.zeros((clips.H, clips.W, 1))
    glow[60:300, 150:520] = 1

    def frames():
        for i in range(90):
            k = 0 if i < 30 else max(0, 1 - (i - 30) / 24)
            yield b if i >= 45 else (a * (1 - k * glow) + 255 * k * glow).astype(np.uint8)
    s = scan(tmp_path, frames())
    assert s.cuts == pytest.approx([1.5], abs=0.04) and len(s.flashes) == 1
