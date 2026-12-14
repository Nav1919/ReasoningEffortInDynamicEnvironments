"""Check anticipatory summaries, simulator search, and headless research figures.

Run python -m unittest discover -s anticipate/tests -p test_reporting.py.
Uses synthetic saved records, deterministic simulator transitions, and temporary
figures. The replay CLI is exercised without inference or ffmpeg.
"""

import csv
from contextlib import redirect_stdout
import io
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
from PIL import Image

from age_study.common import make_env, player_y
from anticipate import check_reflex, visualize
from anticipate.check_forecast import load_snapshots
from anticipate.analysis import motivation_deadline, plot_final, summarize_final

PNG = b"\x89PNG\r\n\x1a\n"
REPLAY = Path(__file__).resolve().parents[1] / "video" / "replay_freeway.py"


def record(condition, mode, seed, metric, *, snapshot=None):
    score = dict(
        height_gained=metric if mode == "frozen" else None,
        reached_goal=mode == "live" and metric == 9,
        max_height=metric,
        crashes=0,
        turns_to_goal=12 if mode == "live" and metric == 9 else None,
    )
    return dict(
        status="finished",
        config=dict(mode=mode, condition=condition, speed=1000, B=1000,
                    difficulty="H", seed=seed, snapshot=snapshot),
        score=score,
        rows=[dict(tokens=4, model_calls=1), dict(tokens=6, model_calls=0)],
    )


class ReportingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_summary_joins_only_matched_snapshot_or_game_at_same_setting(self):
        paired = [
            record("fixed_budget", "frozen", 2, 2, snapshot="matched"),
            record("anticipatory", "frozen", 2, 4, snapshot="matched"),
            record("fixed_budget", "frozen", 2, 7, snapshot="now-only"),
            record("anticipatory", "frozen", 2, 0, snapshot="early-only"),
            record("fixed_budget", "live", 2, 3),
            record("anticipatory", "live", 2, 9),
            record("fixed_budget", "live", 3, 8),
        ]
        log = self.root / "cases.jsonl"
        truncated = dict(paired[0], status="failed")
        log.write_text("not a record\n" + "".join(
            json.dumps(r) + "\n" for r in [*paired, truncated]
        ), encoding="utf-8")
        output = self.root / "summary"
        with patch.object(sys, "argv", ["summarize", "--results", str(log), "--out", str(output)]):
            summarize_final.main()
        with (output / "final_cases.csv").open() as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual(len(rows), len(paired))
        self.assertEqual({r["tokens"] for r in rows}, {"10"})
        self.assertEqual({r["calls"] for r in rows}, {"1"})
        summary = json.loads((output / "final_agg.json").read_text())
        self.assertEqual(summary, summarize_final.summarize(summarize_final.load(log)))
        self.assertEqual(summary["n_cases"], len(paired))
        differences = summary["paired_antic_minus_fixed"]
        self.assertEqual(differences["frozen|height_gained|1000|1000"], {"n": 1, "diff": [2.0] * 3})
        self.assertEqual(differences["live|max_height|1000|1000"], {"n": 1, "diff": [6.0] * 3})
        self.assertEqual(differences["live|max_height|250|1000"], {"n": 0, "diff": [None] * 3})
        self.assertEqual(summary["live"]["fixed_budget_1000|1000"]["ttg"], [None] * 3)

    def test_result_figures_render_from_small_aggregate(self):
        frozen, live = {}, {}
        for speed, budget in plot_final.SETTINGS:
            for condition in ("anticipatory", "fixed_budget"):
                frozen[f"{condition}_{budget}|{speed}"] = {"crashes": [3, 2, 4], "gain": [2, 1, 3]}
        for speed in (1_000, 250):
            for condition, _ in plot_final.CONDITIONS:
                live[f"{condition}|{speed}"] = {"goal": [0.5, 0.4, 0.6], "crashes": [4, 3, 5]}
        source = self.root / "aggregate.json"
        source.write_text(json.dumps({"frozen": frozen, "live": live}), encoding="utf-8")
        target = self.root / "figures"
        with patch.object(sys, "argv", ["plot", "--agg", str(source), "--out", str(target)]):
            with matplotlib.rc_context():
                plot_final.main()
        self.assertEqual({p.name for p in target.iterdir()}, {
            "fig_A_frozen_think_now_vs_earlier.png",
            "fig_B_live_games_think_now_vs_earlier.png",
            "fig_C_all_conditions_live.png",
        })
        for p in target.iterdir():
            with p.open("rb") as image:
                self.assertEqual(image.read(8), PNG)

    def test_short_search_matches_explicit_action_sequences(self):
        def score(actions):
            env, _ = make_env("H", 2, "")
            collisions = 0
            for action in actions:
                height = player_y(env)
                _, done, _, collision = env.step(action)
                collisions += int(collision)
                if done:
                    final = 9 if action == "U" and height == 8 else player_y(env)
                    return final - motivation_deadline.PENALTY * collisions
            return player_y(env) - motivation_deadline.PENALTY * collisions

        env, _ = make_env("H", 2, "")
        actions = tuple(itertools.product("USD", repeat=3))
        self.assertEqual(motivation_deadline.best_value(env, 3), max(map(score, actions)))
        with patch.object(motivation_deadline, "HORIZON", 3):
            self.assertEqual(motivation_deadline.up_then_optimal(env, 1),
                             max(score(a) for a in actions if a[0] == "U"))
        self.assertEqual(env.game_turn, 0)

    def test_motivation_cli_writes_token_deadline_table_and_figure(self):
        snapshots = [
            dict(difficulty="E", seed=0, prefix="", turn=0),
            dict(difficulty="H", seed=2, prefix="S", turn=1),
        ]
        calls = [
            dict(id="E-s0-t0-0", mode="deliberate", rep=0, completion_tokens=19),
            dict(id="H-s2-t1-1", mode="deliberate", rep=0, completion_tokens=650),
            dict(id="H-s2-t1-1", mode="deliberate", rep=1, completion_tokens=9_999),
        ]
        for name, rows in (("snapshots.jsonl", snapshots), ("calls.jsonl", calls)):
            (self.root / name).write_text("".join(json.dumps(row) + "\n" for row in rows),
                                          encoding="utf-8")
        target = self.root / "figures"
        with (
            patch.object(motivation_deadline, "DATA", self.root),
            patch.object(motivation_deadline, "HORIZON", 3),
            patch.object(sys, "argv", ["deadlines", "--out", str(target)]),
            matplotlib.rc_context(),
            redirect_stdout(io.StringIO()),
        ):
            motivation_deadline.main()
        with (target / "motivation_deadline_table.csv").open() as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual(sum(int(row["n"]) for row in rows), 2)
        self.assertLessEqual(max(float(row["med_tok"]) for row in rows), 650)
        self.assertTrue(all(float(row["intime_1000"]) == 1 for row in rows))
        with Image.open(target / "fig0_motivation_deadline.png") as image:
            self.assertEqual(image.format, "PNG")

    def test_reflex_checker_confirms_saved_prefixes_and_counts_hazard_actions(self):
        ids = {"E-s0-t37-1", "E-s0-t13-23"}
        snapshots = [row for row in load_snapshots() if row["id"] in ids]
        self.assertEqual({row["id"] for row in snapshots}, ids)
        totals, hazards, ends, mismatches = check_reflex.check_reflex(snapshots)
        self.assertEqual(totals["snapshots"], len(snapshots))
        self.assertEqual(totals["height_matches"], len(snapshots))
        self.assertEqual(totals["safe_prefixes"], len(snapshots))
        self.assertEqual(totals["played_moves"], totals["planned_moves"])
        hazard_cases = totals["snapshots"] - hazards[None]
        self.assertEqual(hazard_cases, 1)
        self.assertEqual(totals["hazard_probes"], 3 * hazard_cases)
        self.assertEqual(totals["all_moves_collide"], hazard_cases)
        self.assertEqual(dict(ends), {"goal": 1, "hazard": 1})
        self.assertEqual(mismatches, [])

    def test_traffic_visualization_writes_a_headless_png(self):
        env, _ = make_env("H", 2, "")
        observation = env.observe()
        traffic, path = visualize._traffic_and_path(observation)
        self.assertEqual(len(traffic), 10)
        self.assertTrue(all(len(row) == len(visualize.TURNS) for row in traffic))
        self.assertEqual(path["heights"][0], player_y(env))
        with patch.object(visualize, "FIGURES", self.root):
            visualize._save_plot("fixture", traffic, path)
        with Image.open(self.root / "fixture.png") as image:
            self.assertEqual(image.format, "PNG")
            self.assertGreater(image.width, 0)

    def run_replay(self, corrupt=False):
        env, _ = make_env("H", 2, "")
        _, _, _, collision = env.step("S")
        height = player_y(env)
        rows = [dict(action="S", goal=False, height=height + int(corrupt),
                     turn=0, job=None, source="reflex", crash=bool(collision))]
        config = dict(mode="live", speed=1000, B=1000, difficulty="H", seed=2)
        log = self.root / "replay.jsonl"
        log.write_text("".join(
            json.dumps(dict(config=dict(config, condition=c), rows=rows,
                            score=dict(reached_goal=False, crashes=int(collision)))) + "\n"
            for c in ("fixed_budget", "anticipatory")
        ), encoding="utf-8")
        fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for source, target in (
            ("DejaVuSans.ttf", "Inter-Regular.otf"),
            ("DejaVuSans-Bold.ttf", "Inter-Bold.otf"),
        ):
            shutil.copyfile(fonts / source, self.root / target)
        return subprocess.run(
            [sys.executable, str(REPLAY), "--results", str(log), "--fonts", str(self.root),
             "--turns", "1", "--frames", "0,1"],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )

    def test_replay_rejects_corrupt_height_before_writing_frames(self):
        result = self.run_replay(corrupt=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("replay does not match the log", result.stderr)
        self.assertFalse((self.root / "test_0.png").exists())

    def test_replay_validates_both_conditions_and_renders_frames(self):
        result = self.run_replay()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("fixed_budget: 1/1 turns match the log", result.stdout)
        self.assertIn("anticipatory: 1/1 turns match the log", result.stdout)
        for frame in (0, 1):
            with Image.open(self.root / f"test_{frame}.png") as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.size, (1280, 720))
