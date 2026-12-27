import asyncio
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.server.fastmcp.exceptions import ToolError
from mcp.client.stdio import stdio_client

import mcp_server
from video_eyes import viewer

ROOT = Path(__file__).parent.parent


def test_real_client_gets_words_and_pictures(shots):
    async def go():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")])) as (r, w):
            async with ClientSession(r, w) as c:
                await c.initialize()
                names = {t.name for t in (await c.list_tools()).tools}
                good = await c.call_tool("watch", {"source": str(shots), "start": 1.2, "end": 1.8})
                bad = await c.call_tool("skim", {"source": "C:/no/such.mp4"})
                return names, good, bad
    names, good, bad = asyncio.run(go())
    assert names == {"skim", "watch", "look", "listen"}
    assert good.content[0].text.startswith("WATCH") and good.content[1].type == "image"
    assert bad.isError and "Could not find" in bad.content[0].text


def test_slow_job_can_be_collected_later(monkeypatch):
    import time
    monkeypatch.setattr(mcp_server, "PATIENCE", 0.1)
    calls = []

    def slow(x):
        calls.append(x)
        time.sleep(0.4)
        return viewer.Result("finished")

    async def go():
        first = await mcp_server._do(slow, 1)
        await asyncio.sleep(0.6)
        return first, await mcp_server._do(slow, 1)
    first, second = asyncio.run(go())
    assert "Still working" in first[0] and second == ["finished"] and calls == [1]
    with pytest.raises(ToolError):
        asyncio.run(mcp_server._do(viewer.skim, "nope.mp4"))
