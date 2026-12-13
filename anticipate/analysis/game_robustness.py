"""Audit archived Freeway cases and estimate paired game-level effects.

Invoke through `python -m anticipate.analysis.summarize_final --game-robustness`
with a saved results file and a fresh output directory. See docs/game-robustness.md.
"""

import gzip
import hashlib
import json
from collections import Counter

import numpy as np


SETTINGS = ((1000, 1000), (1000, 2000), (250, 1000), (250, 2000))
NOW, EARLY = "fixed_budget", "anticipatory"
GAMES = tuple(f"{difficulty}{seed}" for difficulty in "EH" for seed in range(2, 8))
METRICS = ("crossing", "crashes", "tokens", "requests")
N_BOOT = 20_000
BOOT_SEED = 473


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_audited(path):
    """Validate every row and the full archived case grid before estimating effects."""
    records = {}
    case_ids = set()
    starts = {}
    frozen_games = {}
    with path.open("rb") as binary:
        compressed = binary.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                config = record["config"]
                identity = record["case_id"]
                rows = record["rows"]
                score = record["score"]
                require(record["status"] == "finished" and rows, "incomplete case")
                require(identity not in case_ids, "duplicate case ID")
                digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
                require(identity == digest, "case ID does not match config")
                mode, arm, speed, budget = (config[k] for k in ("mode", "condition", "speed", "B"))
                game = f"{config['difficulty']}{config['seed']}"
                require(game in GAMES and mode in ("live", "frozen"), "unexpected game or mode")
                start = game if mode == "live" else config["snapshot"]
                require(bool(start), "missing start ID")
                if mode == "frozen":
                    source = (game, config["snapshot_sha256"], config["prefix"], rows[0]["turn"])
                    require(frozen_games.setdefault(start, source) == source, "snapshot/source mismatch")
                rules = {"backend": "vllm", "schema": 2, "model": "Qwen/Qwen3-8B",
                         "model_seed": 7, "temperature": 0.6, "top_p": 0.95}
                require(all(config[key] == value for key, value in rules.items()), "unexpected model config")
                variant = "A" if arm in ("reflex_only", "code_planner") else "C"
                require(config["variant"] == variant, "unexpected variant")
                key = mode, speed, budget, arm, start
                require(key not in records, "duplicate case design")
                horizon = 100 if mode == "live" else 10
                require(config["max_turns"] == horizon and len(rows) <= horizon, "unexpected horizon")
                if mode == "live":
                    require(rows[0]["turn"] == 0 and config["snapshot"] is None, "invalid live start")
                actual_seed = rows[0]["actual_seed"]
                require(starts.setdefault(game, actual_seed) == actual_seed, "simulator seed mismatch")
                require(all(row["turn"] == rows[0]["turn"] + i for i, row in enumerate(rows)),
                        "nonconsecutive turns")
                require(not any(row["goal"] for row in rows[:-1]), "turns logged after crossing")
                require(mode != "live" or rows[-1]["goal"] or len(rows) == horizon,
                        "live case ended before goal or turn limit")
                crashes = sum(row["crash"] for row in rows)
                expected_score = {"crashes": crashes}
                if mode == "live":
                    goal = rows[-1]["goal"]
                    expected_score.update(reached_goal=goal, turns_to_goal=len(rows) if goal else None,
                                          max_height=max(row["height"] for row in rows))
                else:
                    expected_score["height_gained"] = rows[-1]["height"] - rows[0]["height_before"]
                require(score == expected_score, "score disagrees with turn log")
                for row in rows:
                    job = row["job"]
                    require(row["actual_seed"] == actual_seed, "simulator seed changed within case")
                    require(all(row[k] == config[k] for k in ("seed", "mode", "condition", "B", "variant", "speed")),
                            "turn config differs from case")
                    require(not job or (job["error"] is None and job["call_turn"] == row["turn"]),
                            "failed or misplaced request inside finished case")
                    require(all(type(row[k]) is int and row[k] >= 0 and row[k] == (job[k] if job else 0)
                                for k in ("tokens", "model_calls")), "request totals disagree with job")
                records[key] = {
                    **score, "game": game, "tokens": sum(row["tokens"] for row in rows),
                    "requests": sum(row["model_calls"] for row in rows),
                    "jobs": sum(row["job"] is not None for row in rows),
                    "plan_turns": sum(row["source"] == "plan" for row in rows),
                    "hazards": dict(Counter(row["hazard_in"] for row in rows if row["hazard_in"] is not None)),
                }
                case_ids.add(identity)
            except (KeyError, TypeError, ValueError, IndexError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error

    require(len(frozen_games) == 100, f"expected 100 saved starts, found {len(frozen_games)}")
    expected = set()
    for speed in (1000, 250):
        arms = [(arm, budget) for arm in (NOW, EARLY) for budget in (1000, 2000)]
        arms += [(arm, None) for arm in ("instant", "full_thinking", "reflex_only", "code_planner")]
        arms += [("time_window", speed - 1)]
        for mode, ids in (("live", GAMES), ("frozen", frozen_games)):
            expected.update((mode, speed, budget, arm, start) for arm, budget in arms for start in ids)
    missing, extra = expected - records.keys(), records.keys() - expected
    require(not missing and not extra,
            f"incomplete grid: {len(missing)} missing, {len(extra)} unexpected; "
            f"examples: {list(missing)[:3]} / {list(extra)[:3]}")
    require(len(set(starts.values())) == len(GAMES), "different game IDs share a simulator seed")
    return records


def game_draws(games, rng, n=N_BOOT):
    """Resample IDs within each represented difficulty, retaining its observed size."""
    groups = [np.array([i for i, game in enumerate(games) if game[0] == d]) for d in "EH"]
    return np.concatenate([rng.choice(group, (n, len(group))) for group in groups if len(group)], axis=1)


def interval(values, draws):
    values = np.asarray(values, dtype=float)
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}


def analyze(records):
    rng = np.random.default_rng(BOOT_SEED)
    draws = game_draws(GAMES, rng)
    settings = []
    game_rows = []
    for speed, budget in SETTINGS:
        rows = {arm: [records["live", speed, budget, arm, game] for game in GAMES] for arm in (NOW, EARLY)}
        metrics = {}
        for metric in METRICS:
            key = "reached_goal" if metric == "crossing" else metric
            now, early = (np.asarray([row[key] for row in rows[arm]], dtype=float) for arm in (NOW, EARLY))
            metrics[metric] = {NOW: interval(now, draws), EARLY: interval(early, draws),
                               "difference": interval(early - now, draws)}
        for arm, games in rows.items():
            for row in games:
                game_rows.append({"speed": speed, "budget": budget, "arm": arm,
                                  **{k: v for k, v in row.items() if k != "hazards"}})
        settings.append({"speed": speed, "budget": budget, "n_pairs": len(GAMES), "metrics": metrics,
                         "jobs_per_game": {arm: float(np.mean([r["jobs"] for r in games]))
                                           for arm, games in rows.items()}})

    # A separate estimand for saved trap states: average paired snapshot changes
    # within each source game first, then weight the represented games equally.
    frozen = []
    for speed, budget in SETTINGS:
        by_game = {}
        for (mode, rate, cap, arm, snapshot), early in records.items():
            if (mode, rate, cap, arm) == ("frozen", speed, budget, EARLY):
                now = records["frozen", speed, budget, NOW, snapshot]
                by_game.setdefault(early["game"], []).append(
                    [early[k] - now[k] for k in ("height_gained", "crashes")])
        source_games = sorted(by_game)
        cluster_draws = game_draws(source_games, rng)
        means = np.asarray([np.mean(by_game[g], axis=0) for g in source_games])
        frozen.append({"speed": speed, "budget": budget, "snapshot_pairs": sum(map(len, by_game.values())),
                       "source_games": {g: len(by_game[g]) for g in source_games},
                       "height_gained": interval(means[:, 0], cluster_draws),
                       "crashes": interval(means[:, 1], cluster_draws)})

    hard_fast = [records["live", 250, 2000, EARLY, g] for g in GAMES if g.startswith("H")]
    lead = 8
    return {"bootstrap": {"draws": N_BOOT, "seed": BOOT_SEED, "unit": "difficulty + seed",
                          "stratified_by": "difficulty", "interval": "95% percentile, pointwise"},
            "audit": {"records": len(records), "live": sum(k[0] == "live" for k in records),
                      "frozen": sum(k[0] == "frozen" for k in records)},
            "live": settings, "frozen": frozen, "live_game_rows": game_rows,
            "fast_2000": {"lead_turns": lead, "hard_games": hard_fast,
                          "hard_hazard_turns": sum(sum(r["hazards"].values()) for r in hard_fast),
                          "hard_eligible_turns": sum(n for r in hard_fast for h, n in r["hazards"].items()
                                                     if h > lead + 1),
                          "code_search": [records["live", 250, None, "code_planner", g] for g in GAMES],
                          "default_rule": [records["live", 250, None, "reflex_only", g] for g in GAMES]}}


def latex_table(result):
    """Compact display of the paired effect and its pointwise CI in each cell."""
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Setting & Crossings (pp) & Crashes & Tokens & Requests \\",
        r"\midrule",
    ]
    for setting in result["live"]:
        speed = "Medium" if setting["speed"] == 1000 else "Fast"
        cells = [f"{speed}, {setting['budget'] // 1000}k"]
        for metric in METRICS:
            effect = setting["metrics"][metric]["difference"]
            scale, precision = (100, 0) if metric == "crossing" else (1, 0 if metric == "tokens" else 1)
            vals = [round(scale * effect[k], precision) for k in ("mean", "low", "high")]
            vals = [v if v else 0.0 for v in vals]
            mean, low, high = (f"{x:,.{precision}f}" for x in vals)
            cells.append(f"${mean}$ [{low}, {high}]")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])
