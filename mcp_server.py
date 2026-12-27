"""Video Eyes MCP server: lets Claude watch a video as movement and sound over time."""
from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor

from mcp.server.fastmcp import FastMCP, Image
from mcp.server.fastmcp.exceptions import ToolError

from video_eyes import sound, viewer
from video_eyes.media import VideoError

mcp = FastMCP("video-eyes", instructions=(
    "Video Eyes lets you watch videos. Whenever the user gives a video file or link, or asks about something in one, "
    "use it instead of pulling single frames or only a transcript. Start with skim, then watch the moments that matter. "
    "Judge movement from watch, never from one frame. Tell the user what you watched closely and what you only skimmed."))

PATIENCE = 50  # seconds; some apps give up on a tool call after 60
_pool = ThreadPoolExecutor(3)
_jobs: dict[tuple, Future] = {}


async def _do(fn, *args) -> list:
    """Runs in the background. A long job answers 'still working', and the same call again picks it up."""
    key = (fn.__name__, *args)
    if key not in _jobs:
        _jobs[key] = _pool.submit(fn, *args)
    job = _jobs[key]
    try:
        r = await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(job)), PATIENCE)
    except asyncio.TimeoutError:
        return ["Still working on this video. Call the same tool again with the same arguments to get the result."]
    except VideoError as e:
        raise ToolError(str(e)) from None
    finally:
        if job.done():
            _jobs.pop(key, None)
    return [r.text, *(Image(data=p, format="jpeg") for p in r.pictures)]


@mcp.tool()
async def skim(source: str) -> list:
    """Start here for any video. Light pass over the whole thing: overview frames plus one timeline of cuts, flashes,
    camera and subject movement, beats, sound hits and speech. Suggests which moments deserve a closer watch.

    source: a file path in any video format (mp4, mov, mkv, webm, avi, gif and more) or a web link."""
    return await _do(viewer.skim, source)


@mcp.tool()
async def watch(source: str, start: float, end: float, fps: float = 0, region: str = "", arrows: bool = True) -> list:
    """Watch a stretch closely to see how things move: up to 60 time-stamped frames in order, with trails showing where
    things went, measured direction and speed, the camera's own movement, and the sound on the same clock.
    Best on 1 to 8 seconds. Use for anything about motion, timing, order, counting, transitions or animation feel.

    start, end: seconds. fps: leave 0 to put more frames where more happens, or set a steady rate (up to the file's own) for slow motion.
    region: zoom into part of the picture as left,top,width,height shares, such as 0.5,0,0.5,0.5 for the top right quarter.
    arrows: set false for clean frames without trails."""
    return await _do(viewer.watch, source, start, end, fps, region, arrows)


@mcp.tool()
async def look(source: str, time: float, region: str = "", count: int = 1) -> list:
    """One moment, large: for reading text or checking detail. count gives up to 6 neighbouring frames.
    Not for judging movement; use watch for that."""
    return await _do(viewer.look, source, time, region, count)


@mcp.tool()
async def listen(source: str, start: float, end: float) -> list:
    """The sound of a stretch in detail: a picture of the sound, beats, hits, silence, changes and timed speech."""
    return await _do(viewer.listen, source, start, end)


if __name__ == "__main__":
    sound.load()
    mcp.run()
