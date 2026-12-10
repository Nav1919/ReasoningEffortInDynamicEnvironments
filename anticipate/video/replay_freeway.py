# Render a paired recorded game so reviewers can see the relative timing of moves and crashes.
# Run python anticipate/video/replay_freeway.py --help. Uses saved final JSONL, replay
# verification in the pinned simulator, Pillow, and ffmpeg for video.
# Added regression coverage: anticipate/tests/test_reporting.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/75).
# Remaining coverage: Full video encoding remains unverified.

"""Side-by-side replay: Think Now vs Think Earlier on one Freeway game.

Re-simulates the game from the logged actions (the simulator is deterministic),
then renders frames and pipes them to ffmpeg. See anticipate/video/VIDEO_SCRIPT.md.
"""
import argparse, os, sys, json, re, copy, subprocess
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True, help='final.jsonl from the anticipate-results branch')
ap.add_argument('--repo', default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                help='repo root (for age_study.common); defaults to this checkout')
ap.add_argument('--difficulty', default='H', choices=['E', 'H'])
ap.add_argument('--seed', type=int, default=2)
ap.add_argument('--speed', type=int, default=1000, choices=[1000, 250])
ap.add_argument('--budget', type=int, default=1000, choices=[1000, 2000])
ap.add_argument('--turns', type=int, default=0, help='turns to show (0 = until Think Earlier crosses, else 30)')
ap.add_argument('--frames', help='comma-separated turns to save as test PNGs instead of a video')
ap.add_argument('--out', default='replay.mp4')
ap.add_argument('--fonts', default='/usr/share/fonts/opentype/inter', help='folder with Inter-Regular.otf and Inter-Bold.otf')
ARGS = ap.parse_args()
sys.path.insert(0, os.path.abspath(ARGS.repo))
from age_study.common import make_env  # noqa: E402

DIFF, SEED, SPEED, B = ARGS.difficulty, ARGS.seed, ARGS.speed, ARGS.budget
W, H, FPS = 1280, 720, 30
TURN_FRAMES = 18          # 0.6 s per game turn
FONT = os.path.join(ARGS.fonts, 'Inter-Regular.otf')
FONTB = os.path.join(ARGS.fonts, 'Inter-Bold.otf')
ARROW_FONT = None  # set below
f = lambda s, b=False: ImageFont.truetype(FONTB if b else FONT, s)

try:
    ARROW_FONT = ImageFont.truetype('DejaVuSans.ttf', 16)
except OSError:
    ARROW_FONT = ImageFont.load_default()
BG = (250, 250, 248); INK = (30, 32, 36); MUTED = (110, 114, 120)
NOW_C = (120, 125, 135); EARLY_C = (42, 111, 219)
ROAD = (205, 208, 212); CURB = (226, 238, 226); LINE = (240, 240, 240)
CAR = [(214, 96, 77), (233, 163, 59), (96, 160, 122), (130, 110, 190), (70, 140, 200), (200, 120, 160), (160, 150, 90), (90, 170, 170)]
RED = (210, 50, 50); GOAL_C = (34, 139, 84)

recs = [json.loads(l) for l in open(ARGS.results)]
def run(cond):
    r = next(r for r in recs if r['config']['mode'] == 'live' and r['config']['condition'] == cond
             and r['config']['speed'] == SPEED and r['config']['B'] == B
             and r['config']['difficulty'] == DIFF and r['config']['seed'] == SEED)
    env, _ = make_env(DIFF, SEED, '')
    states, match = [(copy.deepcopy(env.cars), env.pos)], 0
    for row in r['rows']:
        env.step(row['action'])
        pos = 0 if row['goal'] else env.pos
        match += (9 - pos) == row['height']   # re-simulated height vs the logged height
        states.append((copy.deepcopy(env.cars), pos))
    print(f'replay check, {cond}: {match}/{len(r["rows"])} turns match the log')
    if match != len(r['rows']):
        sys.exit('replay does not match the log: wrong simulator version or game?')
    return r, states

NOW, NOW_S = run('fixed_budget')
EAR, EAR_S = run('anticipatory')

def plan_of(job):
    m = re.findall(r'Plan:\s*([UDS](?:[ \t]*[UDS])*)', job.get('response') or '')
    return re.sub(r'\s+', ' ', m[-1]).strip() if m else ''

# precompute captions per turn
def captions_early():
    caps, plan, start = [], '', None
    for row in EAR['rows']:
        t, a = row['turn'], row['action']
        j = row['job']
        if j and j['call_turn'] == t:
            plan, start = plan_of(j), t
        if row['source'] == 'plan':
            idx = t - (start + 1)
            caps.append((f'Move: {a}  —  from its plan  [{plan}]', '', EARLY_C, idx))
        elif j and j['call_turn'] == t:
            caps.append((f'Move: {a}  —  default rule while it plans ahead', '', EARLY_C, None))
        else:
            caps.append((f'Move: {a}  —  default rule (no trap ahead)', '', MUTED, None))
    return caps

def captions_now():
    caps = []
    for row in NOW['rows']:
        t, a = row['turn'], row['action']
        if row['source'] == 'llm':
            late = max(1, B // SPEED)
            caps.append((f'Move: {a}  —  model answer, {late} turn{"s" if late > 1 else ""} late', '', RED if row['crash'] else NOW_C, None))
        else:
            caps.append((f'Move: {a}  —  default rule while the model thinks', '', MUTED, None))
    return caps

CAP_E, CAP_N = captions_early(), captions_now()
_done = next((r['turn'] + 1 for r in EAR['rows'] if r['goal']), None)
N_TURNS = ARGS.turns or (_done if _done else 30)

CELL_W, CELL_H = 54, 44
BOARD_W, BOARD_H = 9 * CELL_W, 10 * CELL_H

def draw_board(d, x0, y0, cars, pos, accent):
    for row in range(10):
        y = y0 + row * CELL_H
        fill = CURB if row in (0, 9) else ROAD
        d.rectangle([x0, y, x0 + BOARD_W, y + CELL_H], fill=fill)
        if 0 < row < 9:
            for c in range(9):
                d.line([x0 + c * CELL_W + 14, y, x0 + c * CELL_W + 34, y], fill=LINE, width=2)
    d.text((x0 + 12, y0 + CELL_H / 2), 'GOAL', font=f(16, True), fill=GOAL_C, anchor='lm')
    d.text((x0 + 12, y0 + 9.5 * CELL_H), 'START', font=f(16, True), fill=MUTED, anchor='lm')
    # player column
    d.rectangle([x0 + 4 * CELL_W, y0, x0 + 5 * CELL_W, y0 + BOARD_H], outline=(*accent,), width=2)
    for car in cars:
        if car[3] is None:
            continue
        dr = -1 if car[3] > 0 else 1
        col = CAR[(car[1] - 1) % len(CAR)]
        cells = [car[0] + o * dr for o in range(car[4])]
        for cx in cells:
            if 0 <= cx <= 8:
                y = y0 + car[1] * CELL_H
                d.rounded_rectangle([x0 + cx * CELL_W + 3, y + 7, x0 + (cx + 1) * CELL_W - 3, y + CELL_H - 7], radius=6, fill=col)
        hx = car[0]
        if 0 <= hx <= 8:  # direction arrow on the head
            y = y0 + car[1] * CELL_H + CELL_H / 2
            d.text((x0 + hx * CELL_W + CELL_W / 2, y), '▶' if car[3] > 0 else '◀', font=ARROW_FONT, fill=(255, 255, 255), anchor='mm')
    py = y0 + pos * CELL_H + CELL_H / 2; px = x0 + 4.5 * CELL_W
    d.ellipse([px - 15, py - 15, px + 15, py + 15], fill=(250, 204, 21), outline=INK, width=3)

def panel(img, x0, title, accent, rows, states, caps, t, sub):
    """Draw one agent's panel at game turn t (state after t moves; t=0 = start)."""
    d = ImageDraw.Draw(img, 'RGBA')
    d.text((x0, 40), title, font=f(32, True), fill=accent)
    y0 = 128
    done_at = next((r['turn'] + 1 for r in rows if r['goal']), None)
    tt = min(t, done_at) if done_at else min(t, len(rows))
    cars, pos = states[tt]
    draw_board(d, x0, y0, cars, pos, accent)
    crashes = sum(r['crash'] for r in rows[:tt])
    yb = y0 + BOARD_H + 14
    d.text((x0, yb), f'Turn {tt}', font=f(22, True), fill=INK)
    d.text((x0 + 130, yb), f'Crashes {crashes}', font=f(22, True), fill=RED if crashes else INK)
    if tt >= 1:
        c1, c2, col, idx = caps[tt - 1]
        d.text((x0, yb + 34), c1, font=f(19, True), fill=col)
    flash = rows[tt - 1]['crash'] if 1 <= tt <= len(rows) and not (done_at and t > done_at) else False
    return d, flash, done_at, y0

def frame(t, sub_f=0):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img, 'RGBA')
    left, right = 70, 700
    for x0, title, accent, rows, states, caps, sub in [
        (left, 'Think Now', NOW_C, NOW['rows'], NOW_S, CAP_N, 'Asks about the current board every turn'),
        (right, 'Think Earlier', EARLY_C, EAR['rows'], EAR_S, CAP_E, 'Plans for the board it will face, once a trap appears')]:
        dd, flash, done_at, y0 = panel(img, x0, title, accent, rows, states, caps, t, sub)
        if flash:
            dd.text((x0, 86), 'CRASH: Board Game Resets', font=f(22, True), fill=RED)
            if sub_f < 9:  # red flash across the board for the first 0.3 s of the crash turn
                dd.rectangle([x0, y0, x0 + BOARD_W, y0 + BOARD_H], fill=(210, 50, 50, 110))
        if done_at and t >= done_at:
            dd.rectangle([x0, y0 + 3.6 * CELL_H, x0 + BOARD_W, y0 + 6.4 * CELL_H], fill=(34, 139, 84, 225))
            dd.text((x0 + BOARD_W / 2, y0 + 5 * CELL_H), f'Crossed in {done_at} turns', font=f(40, True), fill=(255, 255, 255), anchor='mm')
    return img

def card(lines):
    img = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(img)
    y = H / 2 - 40 * len(lines) / 2
    for text, size, bold, col in lines:
        d.text((W / 2, y), text, font=f(size, bold), fill=col, anchor='mm'); y += size + 26
    return img

if __name__ == '__main__':
    if ARGS.frames:
        for t in map(int, ARGS.frames.split(',')):
            frame(t, 0).save(f'test_{t}.png')
        sys.exit()
    out = ARGS.out; tmp = out[:-4] + '.part.mp4'
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-crf', '20', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', tmp], stdin=subprocess.PIPE)
    intro = card([('Game Replays on Think Now vs. Think Earlier', 44, True, INK),
                  ('Qwen3-8B plays Freeway under our two strategies', 28, False, INK),
                  ('Think Earlier is our Anticipatory Reasoning Approach', 22, False, MUTED)])
    for _ in range(FPS * 4): p.stdin.write(intro.tobytes())
    for t in range(0, N_TURNS + 1):
        for s in range(TURN_FRAMES):
            p.stdin.write(frame(t, s).tobytes())
    last = frame(N_TURNS, 99)
    for _ in range(FPS * 2): p.stdin.write(last.tobytes())
    n_cr = sum(r['crash'] for r in NOW['rows'])
    e_line = (f'Think Earlier: Manages to cross in {EAR["score"]["turns_to_goal"]} turns with {EAR["score"]["crashes"] or "zero"} crash{"" if EAR["score"]["crashes"] == 1 else "es"}'
              if EAR['score']['reached_goal'] else f'Think Earlier: {EAR["score"]["crashes"]} crashes in 100 turns, never crosses')
    n_line = (f'Think Now: Crosses in {NOW["score"]["turns_to_goal"]} turns with {n_cr} crashes'
              if NOW['score']['reached_goal'] else f'Think Now: Crashes {n_cr} times out of 100 turns, never crosses')
    outro = card([(e_line, 30, True, EARLY_C),
                  (n_line, 30, True, NOW_C)])
    for _ in range(FPS * 5): p.stdin.write(outro.tobytes())
    p.stdin.close(); p.wait()
    if p.returncode == 0: os.replace(tmp, out); print('wrote', out)
