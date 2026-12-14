# Validate the DTF board splits, repair choices, probe metrics, loop gates,
# and CLI paths with fake clients, saved boards, and real simulator replay.
# Run: python -m unittest discover -s dtf/tests -v
# Original tests: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66.

"""Offline Freeway repair tests. Run python -m unittest discover -s dtf/tests -v.
Inputs: frozen snapshots, local replay simulator and fake chat clients. Output: test results.
"""
import json
from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from age_study import common

from dtf.__main__ import main
from dtf.boards import get_boards
from dtf.bootstrap import paired_interval
from dtf.clients import QwenClient
from dtf.fixers import AllFixes, BlindFixer, DiagnosisFixer, NoFixer, RandomFixer
from dtf.fixes import MENU, Setup, apply_fix, worked_example
from dtf.loop import run_loop
from dtf.probes import decide, forecast, reading, timing
from dtf.report import STAGES, load_thresholds, make_report
from dtf.tests.fake import FakeModel


class BoardTests(unittest.TestCase):
    def test_split_isolation(self):
        train, validation, test = (get_boards(split) for split in ("train", "val", "test"))
        self.assertTrue(train and validation and test)
        ids = lambda boards: {board["id"] for board in boards}
        self.assertFalse(ids(test) & (ids(train) | ids(validation)))
        for boards, split in zip((train, validation, test), ("train", "val", "test")):
            self.assertTrue(all(board["split"] == split and board["seed"] in common.SPLITS[split]
                                for board in boards))
        with self.assertRaises(ValueError):
            get_boards("all")

    def test_switches_change_only_their_field(self):
        base = asdict(Setup())
        for name in MENU:
            with self.subTest(name=name):
                changed = asdict(apply_fix(Setup(), name, "fast"))
                self.assertEqual({key for key in base if base[key] != changed[key]}, {name})
        with self.assertRaises(ValueError):
            apply_fix(Setup(), "unlisted")

    def test_targeted_examples_are_train_only(self):
        ids = {board["id"] for board in get_boards("train")}
        for kind in (*reading.KINDS, *forecast.CATEGORIES, "safe_move",
                     *(f"{rate}/{age}" for rate in common.RATES for age in common.AGES)):
            example = worked_example(Setup(targeted_example=kind))
            self.assertIn(example.splitlines()[0].split()[3], ids)
            self.assertTrue(example.startswith("TRAIN worked example "))
            self.assertIn(f"({kind})", example.splitlines()[0])


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.results = {stage: {"score": 1.0} for stage in STAGES}
        self.results["reading"] = dict(score=0.91)
        self.results["forecast"] = dict(
            score=0.80, subcategories=dict(slow=0.50, fast=0.50, wrapping=None),
            examples=[dict(id=f"val-{i}", split="val", category="fast") for i in reversed(range(8))]
            + [dict(id="HELD_OUT_SENTINEL", split="test", category="fast"),
               dict(id="training", split="train", category="fast")])
        self.results["decide"] = dict(score=0.10)

    def test_first_stage_tie_break_order_and_validation_only(self):
        report = make_report(self.results, load_thresholds())
        self.assertEqual(report["first_failing_stage"], "forecast")
        self.assertEqual(report["weakest_category"], "fast")
        self.assertEqual([entry["id"] for entry in report["examples"]], [f"val-{i}" for i in range(5)])
        self.assertEqual(report, make_report(self.results, load_thresholds()))

    def test_threshold_equality_passes_and_timing_can_fail(self):
        scores = {stage: dict(score=0.90) for stage in STAGES}
        scores["timing"]["score"] = 0.899
        self.assertEqual(make_report(scores, load_thresholds())["first_failing_stage"], "timing")
        scores["timing"]["score"] = 0.90
        self.assertIsNone(make_report(scores, load_thresholds())["first_failing_stage"])

    @patch.dict("os.environ", {"DTF_FIXER_API_KEY": "fake-key"})
    def test_fixer_prompts_exclude_test_content_and_blind_diagnosis(self):
        report = make_report(self.results, load_thresholds())

        def chat(url, key, payload):
            self.assertEqual(key, "fake-key")
            prompt = payload["messages"][0]["content"]
            self.assertNotIn("HELD_OUT_SENTINEL", prompt)
            return {"choices": [{"message": {"content": '{"fix":"binding"}'}}]}

        for factory in (DiagnosisFixer, BlindFixer):
            fixer = factory("https://fake.invalid/v1", "fake", transport=chat)
            self.assertEqual(fixer.choose(report, MENU, [])["fix"], "binding")
            self.assertEqual("val-0" in fixer.exchange["prompt"], factory is DiagnosisFixer)
            self.assertTrue(fixer.exchange["reply"])


class ProbeTests(unittest.TestCase):
    def test_fake_worksheet_and_timing(self):
        boards = get_boards("train")[:5]
        fake = FakeModel(boards)
        setup = Setup()
        rows = list(forecast.collect(boards, fake, setup))
        spans = forecast.score(rows)
        self.assertEqual(spans["score"], 1.0)
        self.assertTrue(all(value in (None, 1.0) for value in spans["subcategories"].values()))
        decision = decide.score(rows, setup)
        self.assertEqual(decision["subcategories"]["safety_accuracy"], 1.0)
        self.assertEqual(decision["subcategories"]["follows_own_lines"], 1.0)
        delayed_rows = [(*row[:-1], 1100) for row in rows]
        timed = timing.score(delayed_rows, setup)
        self.assertEqual(len(timed["worlds"]), 6)
        self.assertEqual(timed["worlds"]["250/2"]["turns_late"], 4)
        self.assertEqual(timed["worlds"]["4000/0"]["turns_late"], 0)
        quick_setup = apply_fix(setup, "thinking_mode")
        quick = timing.score(delayed_rows, quick_setup, quick=rows)
        self.assertEqual(quick["worlds"]["250/2"]["turns_late"], 0)
        self.assertEqual(quick["worlds"]["1000/2"]["turns_late"], 1)

    def test_binding_uses_model_labels(self):
        parsed = dict(answer="U", lines=[dict(move="U", safety="UNSAFE"),
                                         dict(move="S", safety="SAFE"),
                                         dict(move="D", safety="SAFE")])
        self.assertEqual(decide.action(parsed, Setup()), "U")
        self.assertEqual(decide.action(parsed, Setup(binding=True)), "S")
        self.assertIsNone(decide.action(dict(parsed, lines=parsed["lines"][:2]), Setup(binding=True)))


class SwitchFormat:
    def choose(self, report, menu, history):
        return dict(fix="board_format", hypothesis="A lane table clarifies the state.",
                    expected_change="Reading accuracy increases at least 0.05.")


class LoopTests(unittest.TestCase):
    def run_fake(self, fixer, *, patched_measure=None):
        boards = get_boards("val")[:5]
        model = FakeModel(boards)
        with tempfile.TemporaryDirectory() as temp, patch("dtf.loop.get_boards", return_value=boards) as loader:
            path = Path(temp) / "log.jsonl"
            if patched_measure:
                with patch("dtf.loop.measure", side_effect=patched_measure):
                    result = run_loop(fixer, model, log_path=path)
            else:
                result = run_loop(fixer, model, log_path=path)
            loader.assert_called_once_with("val")
            self.assertEqual(result["rounds"], [json.loads(line) for line in path.read_text().splitlines()])
        return result

    def test_end_to_end_keeps_improvement(self):
        result = self.run_fake(SwitchFormat())
        first = result["rounds"][0]
        self.assertTrue(first["kept"])
        self.assertEqual(first["diagnosis"]["first_failing_stage"], "reading")
        self.assertEqual(first["stage_change"], 1.0)
        self.assertEqual(first["lanes_change"], 0.0)
        self.assertEqual(first["paired_bootstrap_ci"], dict(
            lower=1.0, upper=1.0, level=0.90, resamples=2000, seed=0, paired_boards=5))
        self.assertEqual(result["setup"]["board_format"], "lanes")

    def test_off_menu_logged_and_stops(self):
        class Invalid:
            def choose(self, report, menu, history):
                return dict(fix="outside", hypothesis="H", expected_change="P")
        result = self.run_fake(Invalid())
        self.assertEqual([row["status"] for row in result["rounds"]], ["invalid"])
        self.assertEqual(result["setup"], asdict(Setup()))

    def test_repeated_switch_is_invalid(self):
        from dtf.loop import measure

        def forced_forecast_failure(*args):
            data, rows, quick = measure(*args)
            data["forecast"]["score"] = 0.3
            return data, rows, quick

        result = self.run_fake(SwitchFormat(), patched_measure=forced_forecast_failure)
        self.assertEqual([row["status"] for row in result["rounds"]], ["kept", "invalid"])

    def test_lanes_guard_reverts(self):
        original = timing.score

        def lower_lanes(rows, setup, *args, **kwargs):
            scores = original(rows, setup, *args, **kwargs)
            if setup.board_format == "lanes":
                scores["mean_lanes"] -= 0.051
            return scores

        with patch("dtf.loop.timing.score", side_effect=lower_lanes):
            result = self.run_fake(SwitchFormat())
        self.assertEqual([row["status"] for row in result["rounds"]], ["reverted"])
        self.assertEqual(result["setup"], asdict(Setup()))

    def test_small_improvement_reverts(self):
        from dtf.loop import measure

        def small_gain(boards, model, setup, factory):
            data, rows, quick = measure(boards, model, setup, factory)
            data["reading"]["score"] = 0.049 if setup.board_format == "lanes" else 0
            return data, rows, quick

        result = self.run_fake(SwitchFormat(), patched_measure=small_gain)
        self.assertEqual([row["status"] for row in result["rounds"]], ["reverted"])

    def test_bootstrap_gate_reverts_when_improvement_is_uncertain(self):
        from dtf.loop import measure

        def sparse_gain(boards, model, setup, factory):
            data, rows, quick = measure(boards, model, setup, factory)
            scores = dict.fromkeys((board["id"] for board in boards), 0.0)
            if setup.board_format == "lanes":
                scores[boards[0]["id"]] = 1.0
            data["reading"].update(board_scores=scores, score=sum(scores.values()) / len(scores))
            return data, rows, quick

        result = self.run_fake(SwitchFormat(), patched_measure=sparse_gain)
        first = result["rounds"][0]
        self.assertEqual(first["stage_change"], 0.2)
        self.assertEqual(first["paired_bootstrap_ci"]["lower"], 0.0)
        self.assertEqual(first["status"], "reverted")
        self.assertIsNone(paired_interval({"one": 1}, {"two": 1}))

    def test_controls(self):
        self.assertEqual(self.run_fake(NoFixer())["rounds"][0]["status"], "control")
        first = self.run_fake(AllFixes())["rounds"][0]
        self.assertEqual(first["fix"], list(MENU))
        self.assertTrue(first["kept"])
        self.assertEqual(RandomFixer(473).choose({}, MENU, []), RandomFixer(473).choose({}, MENU, []))


class CLITests(unittest.TestCase):
    def test_dry_runs_do_not_create_clients_or_outputs(self):
        for command in ("smoke", "loop"):
            with patch("sys.argv", ["dtf", command, "--dry-run"]), patch(
                "dtf.__main__.client"
            ) as model, redirect_stdout(StringIO()) as output:
                main()
            model.assert_not_called()
            self.assertIn("thinking_budget", output.getvalue())
            self.assertIn("3158", output.getvalue())
            self.assertIn("grand total" if command == "loop" else "shared worksheet", output.getvalue())

    def test_budgeted_dtf_routes_reading_and_worksheet(self):
        from age_study.collect_calls import FORCE_WORKSHEET, THINKING_BUDGET
        from age_study.worksheet.answer_key import true_worksheet
        from age_study.worksheet.examples import render_worksheet

        class Tokenizer:
            def apply_chat_template(self, *_args, **_kwargs):
                return "BOARD\n<assistant>\n"

        board = get_boards("train")[0]
        worksheet = render_worksheet(true_worksheet(board["observation"]))
        calls = []

        def request(_url, _key, payload, route):
            calls.append((route, payload))
            if payload["max_tokens"] == 16:
                return {"choices": [dict(message=dict(content='{"answer": false}'))],
                        "usage": {"completion_tokens": 2}}
            if route == "/chat/completions":
                return {"choices": [dict(message=dict(content="", reasoning_content="Wait."),
                                         finish_reason="length")],
                        "usage": {"completion_tokens": THINKING_BUDGET}}
            content = worksheet if payload["prompt"].endswith(FORCE_WORKSHEET) else '{"answer": false}'
            return {"choices": [dict(text=content)], "usage": {"completion_tokens": 22}}

        client = QwenClient("fake/v1", variant="thinking_budget", tok=Tokenizer())
        with patch("dtf.clients.request_api", side_effect=request):
            read = client.complete("Reading task", thinking=True)
            rows = list(forecast.collect([board], client, Setup()))
        self.assertEqual(calls[0][1]["max_tokens"], 16)
        self.assertEqual(calls[0][1]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertTrue(calls[2][1]["prompt"].endswith("Wait." + FORCE_WORKSHEET))
        self.assertEqual(read.tokens, 2)
        self.assertTrue(rows[0][1]["generation"]["cap_hit"])
        self.assertEqual(forecast.score(rows)["format_counts"], {"valid": 1})
        self.assertEqual(client.calls, 3)


if __name__ == "__main__":
    unittest.main()
