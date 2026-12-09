# Making videos of scientific results

This is a general guide to turning a result into a short video: a replay of an agent, a simulation over time, a before/after comparison, or a metric that changes during training. It covers how to decide what to show, how to stay honest, how to build the video in code, and a checklist to run before you share it. A working Python template is at the end.

Our Freeway replay (`VIDEO_SCRIPT.md`) is one worked example of this recipe.

## 1. When a video is worth making

A video earns its place when the result is a **process**: something that happens step by step, where timing or order is the point. Examples:

- Two agents or policies acting in the same environment (a replay)
- A simulation that evolves (particles, a fluid, a spreading signal, cells dividing)
- An algorithm working step by step (a search, an optimizer, attention moving over tokens)
- A model's output changing over training
- A before/after on the same input

If the result is a number, or a comparison of numbers, a figure is better. A video cannot be skimmed, paused on a slide easily, or printed. Use a video **next to** the figure that carries the evidence, not instead of it.

## 2. Principles

1. **One claim per video.** Write it down first, in one sentence with a number ("With the same budget, our method crosses in 20 turns with no crashes; the baseline never crosses"). Everything on screen should serve that sentence.
2. **Replay real data; never reconstruct it.** Draw from logged states, or re-run a deterministic simulator from the logged seed and actions. Never animate what you think happened, and never smooth or fill in steps that weren't logged without saying so.
3. **Verify the replay against the log.** Re-derive something from the replayed states (a position, a score, a crash count) and compare it with the logged value at every step. Stop if any step differs.
4. **Be honest about which example you picked.** One video is one example. Decide the rule for picking before you look (a random run, the median run, or one per outcome), or say plainly that it was picked to illustrate. Put the aggregate result (e.g. "11/12 vs 2/12 across held-out games") on the end card or in the narration.
5. **Treat the conditions identically.** Same layout, same scale, same speed, same colours per role. Any visual difference should come from the data, not from the drawing.
6. **Show, don't decorate.** Avoid flashing overlays, motion that isn't data, and transitions inside the result. A short text label ("CRASH: board resets") is clearer than a full-screen red flash.
7. **Make it readable at a glance.** At 1280×720, body text should be at least 18 px and titles 28 px or more. Use plain words, not variable names. Keep each caption to one line.
8. **Keep it short.** 20–60 seconds. Use a title card of 3–4 s, the replay at 0.4–0.8 s per step, a hold of 1–2 s on the final state, and an end card of 4–5 s.
9. **Use colour that works for everyone.** Avoid red/green as the only distinction, give each role a consistent colour (e.g. grey for baseline, blue for the new method), and also label in text.
10. **Record where it came from.** Note the data file, commit, run settings and command in a README or the video's description, so anyone can make it again.

## 3. Workflow

| Step | What to do | Output |
| --- | --- | --- |
| 1. Claim | Write the one-sentence claim, with its number | One sentence |
| 2. Data | Find the logged states, or the seed and actions to re-simulate. Write the check from principle 3 | A loader and a check that passes |
| 3. Selection | Decide how examples are picked, before looking at the videos | A written rule |
| 4. Storyboard | Title card → step-by-step body → hold → end card. Decide what each step's caption says | A short list of the screens |
| 5. Test frames | Draw 3–4 single frames at the busiest moments, at full size, and look at them | PNGs |
| 6. Render | Render the whole video once | An MP4 |
| 7. Review | Run the checklist in section 6. Watch it once at full speed, as a viewer would | Fixes, if needed |
| 8. Share | Send the MP4 with its provenance note | MP4 + README |

Test frames are the cheapest way to catch problems. Text overlaps, a wrong colour, or a mis-drawn state show up in one PNG, without waiting for a full render.

## 4. Common video formats

- **Side-by-side replay.** Two or more panels with the same layout, stepped together. Freeze a panel once its run ends, and mark the end (e.g. "Crossed in 20 turns"). Best for comparing agents or policies.
- **Time-lapse.** One panel, the state at each step, with a step counter and the key quantity in the caption. Best for simulations.
- **Growing curve.** A line drawn one point per step, with a marker on the newest point. Pair it with the state it summarizes when possible. Best for training dynamics.
- **Before/after.** Two stills, or a slow wipe between them, with labels. Keep it under 10 s; it is often better as a figure.
- **Step-through.** An algorithm on a small example, one step per beat, with the current step highlighted and one line saying what it did.

## 5. Building it in code

The simplest reliable pipeline is: **draw each frame with Python (Pillow or matplotlib), and pipe the raw pixels straight into ffmpeg.** You don't need a separate video editor, and nothing gets written to disk frame by frame.

### Settings that work everywhere

```text
1280×720, 30 fps, H.264 (libx264), -crf 20, -preset veryfast, -pix_fmt yuv420p, -movflags +faststart
```

- `yuv420p` and H.264 play in PowerPoint, Keynote, Google Slides, browsers and phones.
- `+faststart` lets the video start playing before it has fully loaded.
- Draw at the output size. Scaling up afterwards blurs the text.
- **Hold a still by repeating the same frame's bytes;** don't redraw it. Draw each step once, then write it `seconds × fps` times.
- **Write to `name.part.mp4`, and rename when ffmpeg exits 0.** A stopped render then never leaves a short, broken file under the real name.

### Drawing with matplotlib instead of Pillow

If your state is easier to draw as a plot:

```python
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig = plt.figure(figsize=(12.8, 7.2), dpi=100)          # 1280×720
def frame_bytes(t):
    fig.clf(); ax = fig.add_subplot()
    ...                                                  # draw step t
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes()
```

Pass `frame_bytes(t)` to ffmpeg's stdin, exactly as in the template. Fix the axis limits once for the whole video; limits that rescale on every frame make the data look like it is moving when it isn't.

### Editing a finished video

- **Join scenes:** render each to the same size, fps and settings, list them in `list.txt` (`file 'a.mp4'` lines), then run `ffmpeg -f concat -safe 0 -i list.txt -c copy out.mp4`.
- **Add a voice-over or music:** `ffmpeg -i video.mp4 -i audio.m4a -map 0:v -map 1:a -c:v copy -shortest out.mp4`.
- **Cut the ending:** `ffmpeg -i in.mp4 -t 20 -c copy out.mp4`.
- **Make a smaller copy for email or Slack:** `ffmpeg -i in.mp4 -vf scale=960:-2 -crf 26 small.mp4`.
- **Changed what is drawn?** Render again; there is no shortcut.

## 6. Checklist before you share

**Correct**
- [ ] The replay check passed: the replayed states match the log at every step.
- [ ] The numbers on the cards match the results table or paper exactly.
- [ ] Each panel shows the run its label says (condition, seed, setting).

**Honest**
- [ ] The selection rule is stated (in the video, the narration, or the description).
- [ ] The aggregate result is shown next to the single example.
- [ ] Nothing was smoothed, skipped or reordered without saying so.

**Clear**
- [ ] The claim can be read from the end card alone.
- [ ] Text is at least 18 px, nothing overlaps, and each caption is one line.
- [ ] Each condition looks the same apart from its data and colour.
- [ ] It is under about 60 s, and was watched once at full speed.

**Reproducible**
- [ ] The data file, commit, settings and the exact command are recorded.
- [ ] The video plays in the target app (open it in the slides before the talk).

## 7. Template

Copy this as `make_video.py`, then fill in the three functions under "your data" and "your drawing": `load_runs()`, `draw_state()` and `caption()`, plus `check_runs()` and `alert()`. As written, it renders a working demo with made-up sine curves, so you can see the structure before you plug in real data. Replace the demo data before using it for any result.

Needs: Python 3.10+, `pip install pillow`, `ffmpeg` on PATH, and a font file (Inter is used by default; pass `--font` and `--font-bold` to use another).

```bash
python3 make_video.py --frames 0,16,40     # test frames → frame_0.png, …
python3 make_video.py --out result.mp4     # full video
```

```python
"""Generic result-video template: title card -> step-by-step panels -> end card.

Fill in load_runs(), draw_state() and caption() for your own data.
Run:  python3 make_video.py --frames 0,10,40   (test PNGs)
      python3 make_video.py --out result.mp4   (full video)
"""
import argparse, os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='result.mp4')
ap.add_argument('--frames', help='comma-separated steps to save as PNGs instead of a video')
ap.add_argument('--font', default='/usr/share/fonts/opentype/inter/Inter-Regular.otf')
ap.add_argument('--font-bold', default='/usr/share/fonts/opentype/inter/Inter-Bold.otf')
ARGS = ap.parse_args()

W, H, FPS = 1280, 720, 30
STEP_FRAMES = 18                      # seconds per step = STEP_FRAMES / FPS
TITLE_S, HOLD_S, END_S = 4, 2, 5
BG, INK, MUTED = (250, 250, 248), (30, 32, 36), (110, 114, 120)
A_COL, B_COL, ALERT = (120, 125, 135), (42, 111, 219), (210, 50, 50)

def font(size, bold=False):
    return ImageFont.truetype(ARGS.font_bold if bold else ARGS.font, size)

# ---------- 1. your data -------------------------------------------------
def load_runs():
    """Return two (or more) runs to compare. Each run: dict(name, colour, states).
    states[t] = whatever draw_state() needs to draw step t (positions, values, an image...).
    Load these from your logged results; never invent steps."""
    import math
    a = [dict(x=t, y=math.sin(t / 6) * 0.8, alert=(t % 17 == 16)) for t in range(41)]
    b = [dict(x=t, y=math.sin(t / 6) * 0.3, alert=False) for t in range(41)]
    return [dict(name='Baseline', colour=A_COL, states=a), dict(name='Our method', colour=B_COL, states=b)]

def check_runs(runs):
    """Re-derive something from the states and compare it with the logged result.
    Stop if they disagree: a video that does not match the data is worse than none."""
    for r in runs:
        assert len(r['states']) > 1, f"{r['name']}: no steps"

# ---------- 2. your drawing ----------------------------------------------
def draw_state(d, box, run, t):
    """Draw run's state at step t inside box=(x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=(236, 238, 240))
    mid = (y0 + y1) / 2
    d.line([x0, mid, x1, mid], fill=(200, 202, 206), width=2)
    pts = [(x0 + s['x'] / 40 * (x1 - x0), mid - s['y'] * (y1 - y0) / 2.2) for s in run['states'][:t + 1]]
    if len(pts) > 1:
        d.line(pts, fill=run['colour'], width=4)
    px, py = pts[-1]
    d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=run['colour'])

def caption(run, t):
    """One short line per step: what happened and why. Return (text, colour)."""
    s = run['states'][t]
    return (f'Step {t}: value {s["y"]:+.2f}', ALERT if s['alert'] else run['colour'])

def alert(run, t):
    """Text shown above a panel at notable steps (a crash, a threshold crossed), or None."""
    return 'EVENT: threshold crossed' if run['states'][t]['alert'] else None

# ---------- 3. layout (rarely needs changing) ----------------------------
def frame(runs, t):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img, 'RGBA')
    n = len(runs); gap = 60; pw = (W - gap * (n + 1)) / n
    for i, run in enumerate(runs):
        x0 = gap + i * (pw + gap)
        tt = min(t, len(run['states']) - 1)
        d.text((x0, 40), run['name'], font=font(32, True), fill=run['colour'])
        msg = alert(run, tt)
        if msg:
            d.text((x0, 86), msg, font=font(22, True), fill=ALERT)
        draw_state(d, (x0, 128, x0 + pw, 568), run, tt)
        text, col = caption(run, tt)
        d.text((x0, 590), text, font=font(20, True), fill=col)
    return img

def card(lines):
    img = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(img)
    y = H / 2 - 40 * len(lines) / 2
    for text, size, bold, col in lines:
        d.text((W / 2, y), text, font=font(size, bold), fill=col, anchor='mm'); y += size + 26
    return img

def main():
    runs = load_runs(); check_runs(runs)
    steps = max(len(r['states']) for r in runs)
    if ARGS.frames:
        for t in map(int, ARGS.frames.split(',')):
            frame(runs, t).save(f'frame_{t}.png')
        return
    tmp = ARGS.out[:-4] + '.part.mp4'
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '20',
                           '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', tmp],
                          stdin=subprocess.PIPE)
    write = lambda img, n: [ff.stdin.write(img.tobytes()) for _ in range(n)]
    write(card([('Title: the comparison in plain words', 44, True, INK),
                ('Subtitle: what system, what task', 28, False, INK),
                ('Small print: which run is the new method', 22, False, MUTED)]), FPS * TITLE_S)
    for t in range(steps):
        img = frame(runs, t)               # draw once per step, repeat the bytes
        write(img, STEP_FRAMES)
    write(frame(runs, steps - 1), FPS * HOLD_S)
    write(card([('Our method: the result in one line, with its number', 30, True, B_COL),
                ('Baseline: the result in one line, with its number', 30, True, A_COL)]), FPS * END_S)
    ff.stdin.close(); ff.wait()
    if ff.returncode != 0:
        sys.exit('ffmpeg failed; the partial file was kept as ' + tmp)
    os.replace(tmp, ARGS.out); print('wrote', ARGS.out)

if __name__ == '__main__':
    main()
```
