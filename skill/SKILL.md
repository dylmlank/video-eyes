---
name: watch-video
description: Watch a video and understand its motion, timing and sound, using the Video Eyes tools. Use whenever the user gives a video file or video link (mp4, mov, mkv, webm, avi, gif, YouTube, TikTok and so on) or asks what happens, how something moves, whether an edit, cut, transition or animation feels right, how a reference video was made, what went wrong in a game or screen recording, or what a tutorial shows. Use it instead of extracting frames with ffmpeg or reading only a transcript.
---

# Watching a video

The tools are `skim`, `watch`, `look` and `listen` from the `video-eyes` server. If they are deferred, load them together with ToolSearch: `select:mcp__video-eyes__skim,mcp__video-eyes__watch,mcp__video-eyes__look,mcp__video-eyes__listen`.

## Order

1. **skim** the whole video once. Read the movement lines and the strip, not only the frames.
2. Choose what to **watch** closely, from two places: the moments skim suggests, and the moments the user's question is about (speech times and overview frames help you find them). 1 to 8 seconds at a time.
3. Watch again when it matters: a higher `fps` for fast action, `region` to zoom in on something small, `arrows: false` if trails cover the detail.
4. **look** for text or fine detail in one frame. **listen** when the sound itself is the question.

For a clip under about 8 seconds, go straight to `watch` over all of it.

## Reading motion

- Follow the same object from frame to frame before saying what it did. Compare its position against the background, not only against the picture edge.
- Camera and subject are separate. "Camera moves right" means the view turned right and the scene slid left. A subject that stays centred while the camera moves is travelling.
- Speeds are picture widths a second: 0.1 slow, 0.5 brisk, 1 or more very fast.
- To count something repeated (bounces, steps, flashes), use the EVENTS list and confirm it in the frames. At normal rates, fast repeats can fall between frames: set a higher `fps`.
- A listed CUT can also be a sudden camera jump, an explosion, a coloured glow or a screen tint, all common in games. A FLASH can be an explosion or a very quick cutaway. Look at the frames on both sides before naming or counting them.
- "Camera unclear" means it could not be measured, not that it was still. Judge it from the pictures.
- Camera speed is an average over the picture. In wide game and action-camera views the sides slide much faster than the middle.
- HOLDS ITS PLACE ON SCREEN means it stayed put while the view moved: a scoreboard or caption, or something the camera follows. Look which.
- PICTURE STOPS or DAMAGED FILE means part of the video could not be seen. Say so to the user.
- TOO FAST TO TELL CUTS means the cut list is not complete there, and cuts-against-the-sound lines are only for the cuts it did find. Watch 1-2 s pieces and judge by the pictures.
- A tempo can be counted at double or half speed, and in syncopated music such as drill the listed beats can sit half a beat off. Before telling the user a cut misses the beat, check it against the nearest sound hit too. If the user knows the tempo, theirs wins.
- MOVING IN PLACE means something keeps changing in one spot. The pictures show whether it spins, shakes or fades, and which way.
- Take times from EVENTS IN ORDER. A "hit" label on a picture sits on the next frame shown, and speech times are loose.
- Busy scenes (people, crowds, 3D games) usually say "too tangled to follow". That is normal: follow the frames yourself.
- Pictures show what a thing is; measurements show when and how fast. If they disagree, watch that part again more closely.

## Answering

- Give times. "At 4.38 the cut lands on the beat" is useful; "the pacing is good" is not.
- For edits, use CUTS AGAINST THE SOUND. Under about 0.04 s reads as on the beat.
- Say what you watched closely and what you only skimmed. Never describe a moment you only have measurements for as if you saw it.
- You read measured sound; you do not hear it. Don't claim how music feels.
- "Still working on this video" means call the same tool again with the same arguments.

## Usage

A skim is about 3,000 to 15,000 tokens and a close watch about 5,000 to 8,000. Skim suggests moments with an estimate. For a long video, watch what the question needs rather than everything.
