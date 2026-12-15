"""Check the forecaster and default rule against the simulator, and the CLIs.

Run python -m unittest -v anticipate.tests.test_fidelity_and_cli from the repo
root. The fidelity checks use 60 saved boards (every eighth) so they stay fast;
python -m anticipate.check_forecast and check_reflex run all 478.
"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from anticipate import run_experiment
from anticipate.analysis import plot_final, summarize_final
from anticipate.check_forecast import check_forecast, load_snapshots
from anticipate.check_reflex import check_reflex
from anticipate.tests.test_analysis import frozen_record, live_record, turn, write_jsonl


class SimulatorFidelityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boards = load_snapshots()[::8]

    def test_forecaster_matches_every_car_update(self):
        results = check_forecast(self.boards)
        self.assertGreater(results.pairs, 0)
        self.assertTrue(results.passed)

    def test_default_rule_replays_exactly_and_every_detected_trap_is_real(self):
        totals, hazards, _, mismatches = check_reflex(self.boards)
        self.assertEqual(mismatches, [])
        self.assertEqual(totals["height_matches"], len(self.boards))
        self.assertEqual(totals["all_moves_collide"] * 3, totals["hazard_probes"])
        self.assertGreater(len(self.boards) - hazards[None], 0)


class CommandLineTests(unittest.TestCase):
    def run_main(self, *argv):
        out = io.StringIO()
        with patch.object(sys, "argv", ["run_experiment", *argv]), redirect_stdout(out):
            code = run_experiment.main()
        return code, out.getvalue()

    def test_count_reports_the_ablation_and_final_grids(self):
        code, text = self.run_main("--ablation", "--variant", "C", "--count")
        self.assertEqual(code, 0)
        self.assertIn("Cases: 48 (48 use the model)", text)
        self.assertIn("live games: 12", text)
        _, text = self.run_main("--final", "--variant", "C", "--count")
        self.assertIn("Cases: 2016", text)

    def test_token_bound_is_zero_for_references_and_capped_by_the_clock(self):
        base = dict(max_turns=10, speed=1000)
        self.assertEqual(run_experiment.token_upper_bound(dict(base, condition="reflex_only")), 0)
        self.assertEqual(run_experiment.token_upper_bound(dict(base, condition="instant")), 80)
        self.assertGreater(run_experiment.token_upper_bound(dict(base, condition="anticipatory")), 10_000)

    def test_fake_ablation_run_finishes_resumes_and_prints_a_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "ablation.jsonl"
            args = ("--ablation", "--fake", "--variant", "C", "--arms", "anticipatory",
                    "--workers", "4", "--out", str(out))
            code, text = self.run_main(*args)
            self.assertEqual(code, 0)
            self.assertIn("Finished: 12 (resumed: 0); failed attempts: 0", text)
            code, text = self.run_main(*args)
            self.assertIn("Finished: 12 (resumed: 12)", text)
            self.assertEqual(len(out.read_text().splitlines()), 12)

    def test_real_backend_needs_a_model_url(self):
        with patch.object(sys, "argv", ["run_experiment", "--pilot", "--variant", "A"]), \
                redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                run_experiment.main()


class FinalFigureTests(unittest.TestCase):
    def test_efficiency_figure_from_archived_paired_summary(self):
        archive = Path(__file__).resolve().parents[1] / "results/robustness/game_robustness.json"
        result = json.loads(archive.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            plot_final.efficiency_figure(result, Path(folder))
            self.assertTrue((Path(folder) / "fig_game_efficiency.pdf").read_bytes().startswith(b"%PDF-"))

    def test_summary_and_plot_scripts_produce_all_figures(self):
        conditions = [("anticipatory", 1000), ("anticipatory", 2000), ("fixed_budget", 1000),
                      ("fixed_budget", 2000)]
        references = ["code_planner", "reflex_only", "full_thinking", "time_window", "instant"]
        records = []
        for speed in (1000, 250):
            for name, B in conditions:
                for game in ("E2", "H2"):
                    records.append(live_record(name, game, name == "anticipatory", 1, [turn(5, 1, job=True)],
                                               B=B, speed=speed))
                for snap in ("s1", "s2"):
                    records.append(frozen_record(name, snap, 1, 0, B=B, speed=speed))
            for name in references:
                records.append(live_record(name, "E2", True, 0, [turn()], B=None, speed=speed))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            write_jsonl(folder / "final.jsonl", records)
            with patch.object(sys, "argv", ["summarize_final", "--results", str(folder / "final.jsonl"),
                                            "--out", str(folder / "agg")]), redirect_stdout(io.StringIO()):
                summarize_final.main()
            agg = json.loads((folder / "agg" / "final_agg.json").read_text())
            self.assertEqual(agg["n_cases"], len(records))
            with patch.object(sys, "argv", ["plot_final", "--agg", str(folder / "agg" / "final_agg.json"),
                                            "--out", str(folder / "figs")]), redirect_stdout(io.StringIO()):
                plot_final.main()
            self.assertEqual(sorted(p.name for p in (folder / "figs").glob("*.png")),
                             ["fig_A_frozen_think_now_vs_earlier.png", "fig_B_live_games_think_now_vs_earlier.png",
                              "fig_C_all_conditions_live.png"])


if __name__ == "__main__":
    unittest.main()
