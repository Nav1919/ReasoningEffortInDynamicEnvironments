# Estimate the consequences of reasoning delay by replaying saved actions at matched simulator end
# turns.
# Use python -m age_study.replay --help. Reads snapshots, paired replies, and cuts, then writes
# scored JSONL with logical delay and progress.
# Tests: age_study/tests/test_age_study.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/62).
# Added regression coverage: age_study/tests/test_age_regressions.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/73).

"""Step 3: replay every saved answer under every (update rate, observation age).

For one snapshot s0, rate R, age a, and a candidate answer (action, tokens):
  1. the world already moved a turns before the call (player held S)
  2. the reply lands after d = floor(tokens / R) more turns (player holds S)
  3. the action is applied
  4. a fixed non-LLM continuation (greedy-safe) plays until a common end turn
     T = a + D_row + 1 + H, where D_row is the longest delay of any candidate
     in this row, so every policy is scored at the same simulated time.
Utility = player y at T minus y at s0. A collision sends the player to y=0,
so it shows up as lost lanes. Reaching the goal counts as y=9.

Candidates per row: fast, deliberate, deliberate interrupted at each cut,
and the fast+delay control (fast's action applied at deliberate's delay).
Paused control (rate-independent): both modes with a = d = 0.

    python -m age_study.replay --data age_study/data --out age_study/data/scored.jsonl
"""
import argparse
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from age_study.common import (AGES, HORIZON_AFTER_ACTION, INTERRUPT_CUTS, RATES, advance,
                              delay_turns, greedy_safe_action, make_env, player_y, step_outcome)


def load_jsonl(path):
    p = Path(path)
    return [json.loads(l) for l in p.open()] if p.exists() else []


def evaluate(env0, y0, wait, action, total_turns):
    env, coll_wait, goal = advance(env0, "S" * wait)
    out = dict(collided_waiting=coll_wait > 0)
    if env.terminal:
        y_end = 9 if goal else player_y(env)
        return dict(out, utility=y_end - y0, collisions=coll_wait, collided_on_action=False,
                    goal=goal)
    _, collided_action, _, _ = step_outcome(env, action)
    env, c2, g2 = advance(env, action)
    collisions, goal = coll_wait + c2, goal or g2
    steps = wait + 1
    while steps < total_turns and not env.terminal:
        env, c3, g3 = advance(env, greedy_safe_action(env))
        collisions += c3
        goal = goal or g3
        steps += 1
    y_end = 9 if goal else player_y(env)
    return dict(out, utility=y_end - y0, collisions=collisions,
                collided_on_action=collided_action, goal=goal)


def score_snapshot(task):
    snap, calls, cuts = task
    env0, _ = make_env(snap["difficulty"], snap["seed"], snap["prefix"])
    y0 = player_y(env0)
    fast, delib = calls["fast"], calls["deliberate"]
    safe_at_obs = {a: not step_outcome(env0, a)[1] for a in "UDS"}
    rows = []
    paused = {m: evaluate(env0, y0, 0, calls[m]["executed_action"], 1 + HORIZON_AFTER_ACTION)
              for m in ("fast", "deliberate")}
    for rate in RATES:
        for age in AGES:
            cands = {
                "fast": (fast["executed_action"], fast["tokens"]),
                "deliberate": (delib["executed_action"], delib["tokens"]),
            }
            for cut, act in cuts.items():
                cands[f"cut{cut}"] = (act, cut)
            for cut in INTERRUPT_CUTS:          # cut beyond the trace = full answer
                cands.setdefault(f"cut{cut}", cands["deliberate"])
            delays = {k: delay_turns(t, rate) for k, (_, t) in cands.items()}
            cands["fast_plus_delay"] = (fast["executed_action"], delib["tokens"])
            delays["fast_plus_delay"] = delays["deliberate"]
            # Extend every candidate to the same end turn so waiting costs remain comparable.
            total = age + max(delays.values()) + 1 + HORIZON_AFTER_ACTION
            results = {}
            for name, (act, tok) in cands.items():
                r = evaluate(env0, y0, age + delays[name], act, total)
                r.update(action=act, tokens=tok, delay=delays[name],
                         stale=bool(safe_at_obs[act] and r["collided_on_action"]))
                results[name] = r
            rows.append(dict(
                id=snap["id"], split=snap["split"], source=snap["source"],
                difficulty=snap["difficulty"], seed=snap["seed"], y0=y0, rate=rate, age=age,
                features=snap["features"], total_turns=total, cands=results,
                paused={m: paused[m]["utility"] for m in paused},
                paused_coll={m: paused[m]["collided_on_action"] for m in paused},
                safe_at_obs=safe_at_obs))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="age_study/data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    data = Path(args.data)
    snaps = {s["id"]: s for s in load_jsonl(data / "snapshots.jsonl")}
    calls = defaultdict(dict)
    for c in load_jsonl(data / "calls.jsonl"):
        if c["rep"] == 0:
            # Use the study's recorded missing-usage defaults only for historical replay.
            tok = c.get("completion_tokens")
            c["tokens"] = tok if tok is not None else (1 if c["mode"] == "fast" else 0)
            calls[c["id"]][c["mode"]] = c
    cuts = defaultdict(dict)
    for c in load_jsonl(data / "interrupts.jsonl"):
        cuts[c["id"]][c["cut"]] = c["executed_action"]
    tasks = [(snaps[i], calls[i], cuts[i]) for i in snaps
             if "fast" in calls[i] and "deliberate" in calls[i]]
    missing = len(snaps) - len(tasks)
    print(f"scoring {len(tasks)} snapshots ({missing} missing a paired call)")
    out = Path(args.out or data / "scored.jsonl")
    with Pool(args.procs) as pool, out.open("w") as f:
        for rows in pool.imap_unordered(score_snapshot, tasks, chunksize=4):
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
