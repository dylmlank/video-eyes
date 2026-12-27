"""Video Eyes from the command line, for agents without the MCP tools, plus the plain-stills version it is scored against.

python eval/ask.py OUT_DIR skim|watch|look|listen|stills VIDEO [numbers and region...]
Prints the text and the paths of the pictures.
"""
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from video_eyes import media, sheet, viewer  # noqa: E402


def stills(source: str) -> viewer.Result:
    """What a frame-picking tool sees: 2 evenly spaced frames a second, with times and nothing else."""
    m = media.open_source(source)
    every = max(1, round(m.fps / 2))  # counted frames, as ffmpeg's own 2 a second can be a quarter second off its label
    cells = [sheet.Cell(t, f) for i, (t, f) in enumerate(media.frames(m, m.fps, width=sheet.cell_width(m.width / m.height)))
             if i % every == 0]
    n = sheet.per_sheet(m.width / m.height)
    return viewer._finish(f"{len(cells)} stills from {m.title}, {m.duration:.2f} s long.",
                          [sheet.sheet(cells[i:i + n]) for i in range(0, len(cells), n)])


if __name__ == "__main__":
    out, what, source, *rest = sys.argv[1:]
    args = [float(a) if a.replace(".", "", 1).isdigit() else a for a in rest]
    try:
        r = (stills if what == "stills" else getattr(viewer, what))(source, *args)
    except media.VideoError as e:
        sys.exit(str(e))
    print(r.text)
    Path(out).mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(r.pictures):
        f = Path(out) / f"{re.sub(r'[^A-Za-z0-9]+', '-', Path(source).stem)[:40]}-{what}-{uuid.uuid4().hex[:6]}-{i}.jpg"
        f.write_bytes(p)
        print("PICTURE", f)
