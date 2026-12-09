# Making Freeway game-replay videos: Think Now vs. Think Earlier

This guide makes a side-by-side replay video, like the one in our talk, for any game in the final run. You don't need a GPU or the model. The final run logged every move each agent made, and the Freeway simulator always plays out the same way given the same moves. The script replays the logged moves and draws each turn.

What you get is an MP4 of about 20–70 seconds at 1280×720 and 30 fps:

1. A 4-second title slide.
2. The two agents side by side on the same game: **Think Now** on the left, **Think Earlier** on the right. Each turn shows the board, the turn and crash counts, and one line saying where the move came from. When Think Now crashes, its board flashes red for a moment and "CRASH: Board Game Resets" appears above it.
3. The video stops when Think Earlier crosses (a green "Crossed in N turns" banner), or after 30 turns if it never crosses.
4. A 5-second end slide with each agent's result for the whole game.

## 1. What you need

- Python 3.10 or later, with `pillow` and `numpy`
- `ffmpeg` on your PATH (`brew install ffmpeg` on a Mac)
- The **Inter** font (`Inter-Regular.otf` and `Inter-Bold.otf`), from https://rsms.me/inter/. Point `--fonts` at the folder that holds them.
- The simulator at the pinned commit:

```bash
pip install pillow numpy "realtime-gym @ git+https://github.com/SALT-NLP/RealtimeGym.git@3d5b3ef37dafee25ca2e8d2e8d71f5fe842eda7b"
```

## 2. Get the code and the results

The script imports `make_env` from `age_study/common.py` in our repo. The results live in Rhea's DiagnoseThenFix repo, on the `anticipate-results` branch. Both repos are public.

```bash
# code: the script is anticipate/video/replay_freeway.py on this branch
git clone --branch anticipatory-reasoning https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments.git repo

# results: one gzipped file, split into parts to stay under GitHub's size limit
git clone --depth 1 --branch anticipate-results https://github.com/shohinirheasarkar/DiagnoseThenFix.git results-repo
cat results-repo/results/freeway-anticipate-freeway-final/final.jsonl.gz.part-* | gunzip > final.jsonl
wc -l final.jsonl   # should print 2016
```


## 3. Pick a game

The full-game ("live") runs are 12 held-out games: difficulty `E` or `H`, seeds 2–7. Each was run at two speeds (`1000` or `250` tokens per turn) and two budgets (`1000` or `2000` tokens). Run this to see how the two agents did in every game for one setting:

```bash
python3 - <<'PY'
import json
SPEED, B = 1000, 1000          # change to compare other settings
rows = {}
for line in open('final.jsonl'):
    r = json.loads(line); c = r['config']
    if c['mode'] == 'live' and c['speed'] == SPEED and c['B'] == B and c['condition'] in ('anticipatory', 'fixed_budget'):
        s = r['score']
        rows.setdefault((c['difficulty'], c['seed']), {})[c['condition']] = (
            f"crossed in {s['turns_to_goal']}" if s['reached_goal'] else 'never crossed', f"{s['crashes']} crashes")
for k, v in sorted(rows.items()):
    print(k, 'Think Earlier:', v['anticipatory'], '| Think Now:', v['fixed_budget'])
PY
```

The talk video uses **Hard, seed 2, speed 1000, budget 1000**. There, Think Earlier crosses in 20 turns with 0 crashes, and Think Now crashes 50 times in 100 turns.

> **Be honest about picking.** One video is one example, picked because it shows the difference clearly. Say so if you show it. The evidence is the 12-game numbers: at medium speed with a 1,000-token budget, Think Earlier crossed 11/12 games and Think Now crossed 2/12. A game where the two tie (for example fast speed with a 2,000-token budget) is worth showing too.

## 4. Check a few frames, then render

Draw single frames first and look at them. That's much faster than rendering the whole video:

```bash
python3 repo/anticipate/video/replay_freeway.py --results final.jsonl --fonts ~/Library/Fonts \
  --difficulty H --seed 2 --speed 1000 --budget 1000 --frames 2,8,20
# writes test_2.png, test_8.png, test_20.png in the current folder
```

Both commands first print two `replay check` lines; each should read N/N. Then render the video (about 15 seconds on a laptop):

```bash
python3 repo/anticipate/video/replay_freeway.py --results final.jsonl --fonts ~/Library/Fonts \
  --difficulty H --seed 2 --speed 1000 --budget 1000 --out replay_H2.mp4
```

| Option | What it does | Default |
| --- | --- | --- |
| `--results` | Path to `final.jsonl` | required |
| `--repo` | Folder that contains `age_study/` | this checkout |
| `--difficulty`, `--seed` | Which game: `E`/`H`, seed 2–7 (0–1 were dev seeds and aren't in the final file) | `H`, `2` |
| `--speed` | Tokens per game turn: `1000` (medium) or `250` (fast) | `1000` |
| `--budget` | Thinking budget for both agents: `1000` or `2000` | `1000` |
| `--turns` | Turns to show; `0` = stop when Think Earlier crosses (30 if it never does) | `0` |
| `--frames` | Save these turns as PNGs instead of making a video | off |
| `--out` | Output file | `replay.mp4` |
| `--fonts` | Folder with `Inter-Regular.otf` and `Inter-Bold.otf` | `/usr/share/fonts/opentype/inter` |

The script first writes `<name>.part.mp4`, and renames it only when ffmpeg finishes cleanly, so a stopped render never leaves a broken file under the final name.

## 5. How to read the replay

- **Think Now** (the `fixed_budget` condition) asks the model about the *current* board every turn. Its answer lands `budget ÷ speed` turns later (1 turn at medium speed with 1k tokens), when the board has already moved. The caption "model answer, N turns late" marks those moves.
- **Think Earlier** (the `anticipatory` condition, prompt variant C) calls the model only when the forecaster sees a trap coming. It shows the model the board it will face when its thinking lands, and plays the returned plan, e.g. `[D D D D D D]`.
- On every other turn, both agents play the same **default rule**: Up if safe, else Stay, else Down.
- **A crash resets the whole world**, cars included, to the game's starting layout. That's why Think Now's board jumps back after each crash.
- **Board drawing:** rows are lanes, with the goal at the top and the start at the bottom. The outlined column is the player's column. Each car's arrow shows the direction it moves.

## 6. Changing the look

Everything is near the top of the script, or in `frame()`, `panel()` and the `__main__` block:

- **Slide text:** the `intro = card([...])` and `outro = card([...])` lines. Each entry is `(text, font size, bold?, colour)`.
- **Speed of play:** `TURN_FRAMES = 18` means 0.6 s per game turn at 30 fps. Use 12 for faster, 24 for slower.
- **Colours:** `NOW_C` (grey) and `EARLY_C` (blue) for the two agents; `RED` for crashes; `CAR` for car colours by lane.
- **Captions:** `captions_now()` and `captions_early()` build the "Move: X — …" line for each turn.
- **Size:** `W, H = 1280, 720`. The board cell size is `CELL_W, CELL_H`.

**Built-in check.** Before drawing anything, the script replays each agent's logged moves and compares the player's height on every turn with the logged height. It prints `replay check, fixed_budget: 100/100 turns match the log`, and stops with an error if any turn differs. That usually means a different RealtimeGym version, or the wrong game or seed.
