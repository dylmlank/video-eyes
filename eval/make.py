"""Makes a set of motion questions with known answers.

python eval/make.py SEED CLIPS_DIR ANSWERS_FILE    (keep the answers out of the folder the solver sees)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
from clips import FPS, H, W, ball, texture, write  # noqa: E402

COLOURS = {"red": (50, 50, 230), "green": (60, 190, 60), "blue": (230, 110, 40), "yellow": (40, 220, 240), "purple": (190, 60, 150)}


def direction(rng):
    """A wheel spinning, and a ball that makes one quick dash."""
    turn = int(rng.choice([-1, 1]))
    rate, way = rng.uniform(0.7, 1.6), int(rng.choice([-1, 1]))
    at, n, bg = rng.uniform(1.2, 3.2), 150, texture(int(rng.integers(1e6)))

    def frames():
        for i in range(n):
            t = i / FPS
            f = bg.copy()
            cv2.circle(f, (170, 180), 90, (60, 60, 60), -1, cv2.LINE_AA)
            for k in range(3):
                a = 2 * np.pi * (turn * rate * t + k / 3)
                end = int(170 + 85 * np.cos(a)), int(180 + 85 * np.sin(a))
                cv2.line(f, (170, 180), end, (240, 240, 240) if k else (50, 50, 230), 9, cv2.LINE_AA)
            u = np.clip((t - at) / 0.35, 0, 1)
            x = 330 + 260 * (u if way > 0 else 1 - u)
            yield ball(f, x, 80, color=COLOURS["yellow"])
    return frames(), [("Which way does the wheel spin: clockwise or anticlockwise?", "choice", "clockwise" if turn > 0 else "anticlockwise"),
                      ("When does the yellow ball start its dash, in seconds?", "time", at)]


def speed(rng):
    kind = str(rng.choice(["speeds up", "slows down", "steady", "stops and goes again"]))
    n, bg = 120, texture(int(rng.integers(1e6)))
    u = np.linspace(0, 1, n)
    halt = rng.uniform(0.3, 0.55)
    hold = 0.2
    path = {"speeds up": u ** 2.2, "slows down": 1 - (1 - u) ** 2.2, "steady": u,
            "stops and goes again": np.interp(u, [0, halt, halt + hold, 1], [0, halt / (1 - hold), halt / (1 - hold), 1])}[kind]
    y0, y1 = rng.uniform(60, 300, 2)
    colour = COLOURS[str(rng.choice(list(COLOURS)))]
    seg = np.diff(path)[: n // 2].mean() / np.diff(path)[n // 2:].mean()
    faster = "first" if seg > 1.15 else "second" if seg < 0.87 else "same"
    return (ball(bg, 40 + 560 * p, y0 + (y1 - y0) * p, color=colour) for p in path), [
        ("How does the ball's speed change: speeds up, slows down, steady, or stops and goes again?", "choice", kind),
        ("In which half of the clip (first 2 s or last 2 s) does the ball cover more ground: first, second, or same?", "choice", faster)]


def bounces(rng):
    period, n = int(rng.integers(11, 26)), int(rng.integers(120, 170))
    phase, drift, bg = int(rng.integers(0, 8)), rng.uniform(-1.2, 1.2), texture(int(rng.integers(1e6)))
    pos = []
    for i in range(n):
        u = ((i + phase) % period) / period * 2 - 1
        pos.append((320 + drift * (i - n / 2), 310 - 200 * (1 - u * u)))
    hits = [i for i in range(1, n - 1) if (i + phase) % period == 0]
    return (ball(bg, *p, color=COLOURS["green"]) for p in pos), [
        ("How many times does the ball hit the bottom and bounce back up? Count only full bounces where you see it come down and go up.", "count", len(hits)),
        ("When is the second of those bounces, in seconds?", "time", hits[1] / FPS)]


def flash(rng):
    count, n = int(rng.integers(1, 4)), 150
    starts = sorted(int(x) for x in rng.choice(np.arange(20, 135, 18), count, replace=False) + rng.integers(0, 6))
    length = int(rng.integers(2, 4))
    bg, dx = texture(int(rng.integers(1e6)), 1000, H), rng.uniform(0.5, 1.5)

    def frames():
        for i in range(n):
            if any(s <= i < s + length for s in starts):
                yield np.full((H, W, 3), 245, np.uint8)
            else:
                yield cv2.getRectSubPix(bg, (W, H), (W / 2 + dx * i, H / 2))
    return frames(), [("How many white flashes are there?", "count", count),
                      ("When does the first flash start, in seconds?", "time", starts[0] / FPS)]


def order(rng):
    names = [str(c) for c in rng.permutation(list(COLOURS))[:4]]
    first, gaps = int(rng.integers(25, 80)), rng.integers(4, 11, 3)
    on = dict(zip(names, np.cumsum([first, *gaps])))
    places = {c: 90 + 150 * k for k, c in enumerate(rng.permutation(names))}
    bg = texture(int(rng.integers(1e6)))

    def frames():
        for i in range(135):
            f = bg.copy()
            for c, x in places.items():
                cv2.circle(f, (x, 180), 42, (45, 45, 45), -1, cv2.LINE_AA)
                if i >= on[c]:
                    cv2.circle(f, (x, 180), 36, COLOURS[c], -1, cv2.LINE_AA)
            yield f
    return frames(), [("In what order do the lights come on? Colours, first to last, separated by commas.", "list", names),
                      ("When does the last light come on, in seconds?", "time", int(on[names[-1]]) / FPS)]


def camera(rng):
    kind = str(rng.choice(["only the camera moves", "only the ball moves", "both move"]))
    way = int(rng.choice([-1, 1]))
    cam = way * rng.uniform(2, 5) if kind != "only the ball moves" else 0.0
    own = way * (rng.uniform(5.5, 7) if cam else rng.uniform(2.5, 3.8)) if kind != "only the camera moves" else 0.0
    n, big = 75, texture(int(rng.integers(1e6)), 1700, H)
    x0 = 850 - cam * n / 2

    def frames():
        for i in range(n):
            view = x0 + cam * i
            yield ball(cv2.getRectSubPix(big, (W, H), (view, H / 2)), 850 + own * (i - n / 2) - view + W / 2, 190, color=COLOURS["purple"])
    a = {-1: "left", 1: "right"}[way]
    return frames(), [("Through the scene: only the camera moves, only the ball moves, or both move?", "choice", kind),
                      ("Which way does the thing that moves travel through the scene (the camera's view, the ball, or both together): left or right?", "choice", a)]


if __name__ == "__main__":
    seed, folder, answers = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    kinds = [k for k in (direction, speed, bounces, flash, order, camera) for _ in range(2)]
    truth, asked = {}, {}
    for i, k in enumerate(rng.permutation(len(kinds))):
        name = f"clip{i + 1:02d}"
        frames, questions = kinds[k](rng)
        write(folder / f"{name}.mp4", frames)
        for q, (text, how, answer) in zip("ab", questions):
            asked[name + q] = text
            truth[name + q] = {"topic": kinds[k].__name__, "how": how, "answer": answer}
    (folder / "questions.json").write_text(json.dumps(asked, indent=1))
    answers.write_text(json.dumps(truth, indent=1))
    print(f"{len(kinds)} clips, {len(asked)} questions")
