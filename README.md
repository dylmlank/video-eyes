# Video Eyes

Lets Claude watch a video: what moves, which way, how fast, when, and what sounds go with it.

Claude cannot take a video file, only pictures and text. Video Eyes measures the movement between frames, separates the camera from what moves in front of it, and shows Claude closely spaced frames with trails, on one clock with the sound.

| Tool | What it does |
| --- | --- |
| `skim` | Light pass over the whole video: cuts, flashes, movement, beats, hits, speech, and which moments deserve a closer watch |
| `watch` | A stretch up close: up to 60 frames with trails, direction, speed, camera movement and sound. More frames where more happens |
| `look` | One moment, large, or a few neighbouring frames |
| `listen` | The sound of a stretch in detail |

Just give Claude a video file or link and ask. Any format ffmpeg opens works.

## Set up

Needs ffmpeg on PATH, and Node for YouTube links.

Made and tested on Windows, with Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/dylmlank/video-eyes
cd video-eyes
uv venv --python 3.12 venv
uv pip install --python venv\Scripts\python.exe -r requirements.txt
venv\Scripts\python -c "from video_eyes import sound; sound.load()"
claude mcp add -s user video-eyes -- "$pwd\venv\Scripts\python.exe" "$pwd\mcp_server.py"
New-Item -ItemType Junction -Path "$env:USERPROFILE\.claude\skills\watch-video" -Target "$pwd\skill"
```

The third-to-last line does the slow first start (about half a minute) ahead of time, so Claude does not give up waiting for it.

Claude Desktop: add the same command under `mcpServers` in its config file.

## Tests

```powershell
venv\Scripts\python -m pytest
```

`eval\` scores Claude on motion questions, with Video Eyes against plain evenly spaced stills. `eval\check.py` checks the measured events alone, so it uses no Claude usage:

```powershell
venv\Scripts\python eval\make.py 7 $env:TEMP\clips $env:TEMP\answers.json
venv\Scripts\python eval\check.py $env:TEMP\clips $env:TEMP\answers.json
```

## Good to know

- The video file stays on your PC. The frames, measurements and any speech text go to Claude, like any picture you send it. Links are saved in the temp folder `video-eyes\links` and cleared after a week.
- If a site stops working, update the downloader: `uv pip install --python venv\Scripts\python.exe -U "yt-dlp[default]"`.
- Soft dissolves, flash transitions and blurred whip pans are not listed as cuts. A sudden camera jump, a coloured explosion or a screen tint can be, mostly in games. When everything moves at once, or the camera cannot be measured, it says so instead of guessing.
- Beats are right on most music, but syncopated styles such as drill can put them half a beat off, and sparse drums can read at half speed. If you know the tempo, tell Claude.
- In very fast edits it says where cuts are too quick to list. Ask Claude to watch those parts in 1-2 second pieces.
- Only download videos you are allowed to. It does not get around logins, paywalls or copy protection.
- After changing the code, restart Claude: each app keeps the version it started with.

## License

[MIT](LICENSE)
