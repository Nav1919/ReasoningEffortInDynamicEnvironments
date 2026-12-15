"""Check the result summaries and the no-model control offline.

Run python -m unittest -v anticipate.tests.test_analysis from the repo root.
The records here are small hand-made JSONL files, so no model or GPU is used.
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from anticipate.analysis import scripted_retreat, summarize_ablation, summarize_final


def turn(tokens=0, calls=0, source="reflex", job=False, dropped=0):
    return dict(tokens=tokens, model_calls=calls, source=source,
                job={"tokens": tokens} if job else None, plan_dropped=dropped)


def live_record(condition, game, crossed, crashes, turns, *, B=1000, speed=1000, status="finished"):
    difficulty, seed = game[0], int(game[1:])
    score = dict(reached_goal=crossed, turns_to_goal=len(turns) if crossed else None,
                 crashes=crashes, max_height=9 if crossed else 4)
    return dict(case_id=f"{condition}-{game}-{speed}-{B}", status=status, score=score, rows=turns,
                config=dict(condition=condition, mode="live", difficulty=difficulty, seed=seed,
                            snapshot=None, speed=speed, B=B, variant="C"))


def frozen_record(condition, snap, gain, crashes, *, B=1000, speed=1000):
    return dict(case_id=f"{condition}-{snap}-{speed}-{B}", status="finished",
                score=dict(height_gained=gain, crashes=crashes), rows=[turn(tokens=10, calls=1, job=True)],
                config=dict(condition=condition, mode="frozen", difficulty="E", seed=2,
                            snapshot=snap, speed=speed, B=B, variant="C"))


def write_jsonl(path, records, extra_lines=()):
    with open(path, "w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
        for line in extra_lines:
            stream.write(line + "\n")


def ablation_records():
    plan = [turn(1000, 2, "reflex", True), turn(source="plan"), turn(source="plan")]
    now = [turn(1000, 2, "llm", True)] * 3
    records = []
    for game, (te, nb, pe, tn) in {"E2": (True, True, False, False),
                                   "H2": (True, True, True, False),
                                   "H4": (False, False, True, True)}.items():
        records += [live_record("anticipatory", game, te, 0 if te else 4, plan),
                    live_record("anticipatory_nowboard", game, nb, 1, plan),
                    live_record("anticipatory_periodic", game, pe, 3, plan * 2),
                    live_record("fixed_budget", game, tn, 20, now)]
    return records


class AblationSummaryTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "ablation.jsonl"
        failed = json.dumps(dict(ablation_records()[0], status="failed"))
        write_jsonl(self.path, ablation_records(), extra_lines=[failed, "{not json"])

    def tearDown(self):
        self.dir.cleanup()

    def test_load_keeps_only_finished_records_and_counts_turns(self):
        frame = summarize_ablation.load(self.path)
        self.assertEqual(len(frame), 12)
        row = frame[(frame.arm == "anticipatory") & (frame.game == "H2")].iloc[0]
        self.assertEqual((row.tokens, row.calls, row.llm_requests, row.plan_moves_played), (1000, 2, 1, 2))
        self.assertTrue(row.crossed)

    def test_summary_counts_crossings_and_pairs_with_think_earlier(self):
        summary, games = summarize_ablation.summarize(summarize_ablation.load(self.path))
        self.assertEqual(games, ["E2", "H2", "H4"])
        by_arm = summary.set_index("arm")
        self.assertEqual(list(summary.arm), list(summarize_ablation.ARMS))
        self.assertEqual(by_arm.loc["anticipatory", "crossed"], 2)
        self.assertEqual(by_arm.loc["fixed_budget", "crossed"], 1)
        periodic = by_arm.loc["anticipatory_periodic"]
        self.assertEqual((periodic.crossed_only_here, periodic.crossed_only_think_earlier), (1, 1))
        self.assertAlmostEqual(by_arm.loc["fixed_budget", "mean_crash_diff_vs_think_earlier"], 20 - 4 / 3, places=2)
        self.assertTrue(np.isnan(by_arm.loc["anticipatory", "paired_games"]))

    def test_scripted_control_is_appended_as_a_reference_row(self):
        summary, _ = summarize_ablation.summarize(summarize_ablation.load(self.path))
        scripted = Path(self.dir.name) / "scripted.csv"
        scripted.write_text("mode,crossed,crashes\nlive,True,0\nlive,False,2\nfrozen,,1\n")
        extended = summarize_ablation.add_scripted(summary, scripted)
        last = extended.iloc[-1]
        self.assertEqual((last.arm, last.games, last.crossed, last.mean_crashes), ("scripted_retreat", 2, 1, 1.0))

    def test_main_writes_both_csvs_and_the_figure(self):
        out = Path(self.dir.name) / "out"
        argv = ["summarize_ablation", "--results", str(self.path), "--out", str(out)]
        with patch.object(sys, "argv", argv), patch("builtins.print"):
            summarize_ablation.main()
        for name in ("ablation_cases.csv", "ablation_summary.csv", "ablation.png"):
            self.assertTrue((out / name).stat().st_size > 0, name)
        with open(out / "ablation_cases.csv") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 12)


class FinalSummaryTests(unittest.TestCase):
    def test_bootstrap_ignores_missing_values_and_brackets_the_mean(self):
        mean, low, high = summarize_final.bootstrap([1.0, 2.0, float("nan"), 3.0], np.random.default_rng(0))
        self.assertEqual(mean, 2.0)
        self.assertLessEqual(low, mean)
        self.assertGreaterEqual(high, mean)
        self.assertEqual(summarize_final.bootstrap([], np.random.default_rng(0)), [None, None, None])

    def test_paired_differences_use_matching_games_and_states(self):
        records = []
        for speed in (1000, 250):
            for B in (1000, 2000):
                for game in ("E2", "H2"):
                    records.append(live_record("anticipatory", game, True, 1, [turn(5, 1, job=True)], B=B, speed=speed))
                    records.append(live_record("fixed_budget", game, False, 4, [turn(50, 1, job=True)], B=B, speed=speed))
                records.append(frozen_record("anticipatory", "s1", 1, 0, B=B, speed=speed))
                records.append(frozen_record("fixed_budget", "s1", -1, 2, B=B, speed=speed))
        records.append(live_record("reflex_only", "E2", True, 0, [turn()], B=None))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "final.jsonl"
            write_jsonl(path, records, extra_lines=["garbage"])
            frame = summarize_final.load(path)
            out = summarize_final.summarize(frame)
        self.assertEqual(out["n_cases"], len(records))
        self.assertIn("reflex_only|1000", out["live"])
        pair = out["paired_antic_minus_fixed"]["live|crashes|1000|1000"]
        self.assertEqual((pair["n"], pair["diff"][0]), (2, -3.0))
        self.assertEqual(out["paired_antic_minus_fixed"]["frozen|height_gained|250|2000"]["diff"][0], 2.0)
        self.assertEqual(out["live"]["anticipatory_1000|1000"]["goal"][0], 1.0)


class ScriptedRetreatTests(unittest.TestCase):
    def test_control_runs_think_earlier_with_an_all_down_plan_and_no_model(self):
        from anticipate.run_experiment import ablation_cases
        live = list(ablation_cases(backend="fake", variant="C", arms=["anticipatory"]))[6:8]  # H2, H3
        with patch.object(scripted_retreat, "ablation_cases", return_value=live), \
                patch.object(scripted_retreat, "cases", return_value=[]):
            rows = list(scripted_retreat.rows())
        self.assertEqual([row["game"] for row in rows], ["H2", "H3"])
        self.assertTrue(all(row["status"] == "finished" and row["mode"] == "live" for row in rows))
        self.assertTrue(all(row["crossed"] for row in rows))
        self.assertTrue(all(row["plan_requests"] >= 1 for row in rows))

    def test_main_writes_a_csv_with_live_and_frozen_rows(self):
        fake = [dict(mode="live", game="E2", snapshot=None, speed=1000, status="finished",
                     crossed=True, height_gained=None, crashes=0, plan_requests=0)]
        for speed in (1000, 250):
            fake.append(dict(mode="frozen", game="E2", snapshot="s", speed=speed, status="finished",
                             crossed=None, height_gained=1, crashes=0, plan_requests=1))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "scripted.csv"
            with patch.object(scripted_retreat, "rows", return_value=iter(fake)), \
                    patch.object(sys, "argv", ["scripted_retreat", "--out", str(out)]), \
                    patch("builtins.print") as printed:
                scripted_retreat.main()
            with open(out) as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)
        self.assertIn("1/1 crossed", printed.call_args_list[0].args[0])


if __name__ == "__main__":
    unittest.main()
