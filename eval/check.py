"""Checks the kit's own event lists against known answers. No Claude involved, so it is free to run after any change.

python eval/check.py CLIPS_DIR ANSWERS_FILE    (both from eval/make.py)

Left to Claude, because the text only gives times and places: colours, and which way a wheel spins.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from video_eyes import viewer  # noqa: E402

LABELS = {"speeds up": "speeds up", "slows down": "slows down", "steady": "steady speed", "stops and goes again": "rests"}


def facts(topic: str, a, b, text: str) -> list[tuple[str, bool]]:
    head = text[:text.index("FRAME BY FRAME")]
    at = lambda kind: [float(t) for t in re.findall(rf"^ *([\d.]+)  {kind}", head, re.M)]  # noqa: E731
    near = lambda got, want: any(abs(t - want) <= 0.07 for t in got)  # noqa: E731
    things = re.findall(r"^[ABC] \(.*", head, re.M)
    if topic == "bounces":
        hits = [float(t) for t in re.findall(r"^ *([\d.]+)  TURN .*down to up$", head, re.M)]
        return [("bounce count", len(hits) == a), ("second bounce", len(hits) > 1 and abs(hits[1] - b) <= 0.04)]
    if topic == "flash":
        return [("flash count", len(at("FLASH")) == a), ("first flash", near(at("FLASH")[:1], b))]
    if topic == "order":
        return [("four lights", len(at("CHANGE")) == 4), ("last light", near(at("CHANGE")[-1:], b))]
    if topic == "speed":
        return [("speed", len(things) == 1 and LABELS[a] in things[0]), ("no false events", not at("TURN") and not at("CHANGE"))]
    if topic == "direction":
        start = [float(t) for t in re.findall(r"on screen ([\d.]+)-", head)]
        return [("dash start", near(start, b)), ("wheel noticed", "MOVING IN PLACE" in head)]
    if topic == "camera":
        moving = "camera moves" in text
        return [("camera", moving == ("ball" not in a)), ("ball", ("standing still in the scene" not in head) == (a != "only the camera moves"))]
    raise ValueError(topic)


if __name__ == "__main__":
    folder, answers = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    results = []
    for clip in sorted({k[:-1] for k in answers}):
        a, b = answers[clip + "a"], answers[clip + "b"]
        for name, ok in facts(a["topic"], a["answer"], b["answer"], viewer.watch(str(folder / f"{clip}.mp4"), 0, 60).text):
            results.append(ok)
            if not ok:
                print(f"  wrong: {clip} {a['topic']}, {name} (answers {a['answer']}, {b['answer']})")
    print(f"{sum(results)}/{len(results)} facts right")
