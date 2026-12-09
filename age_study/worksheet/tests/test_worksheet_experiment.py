# Check worksheet prompts, train-only examples, grading, collection, and the fake smoke summary.
# Run python -m unittest discover -s age_study/worksheet/tests -p test_worksheet_experiment.py -v.
# Uses saved snapshots, handmade replies, and mocked chat.
# Covers age_study/worksheet/examples.py, age_study/worksheet/parse.py,
# age_study/worksheet/grade.py, age_study/worksheet/prompts.py, age_study/worksheet/smoke_test.py,
# age_study/worksheet/summary.py, age_study/collect_calls.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/65, https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66.

"""Check prompts, examples, parsing, grading and collection offline.
Run python -m unittest discover -s age_study/worksheet/tests -v.
Inputs: handmade replies, saved snapshots and fake chat. Output: test results.
"""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from age_study import collect_calls
from age_study.common import build_prompt as original_prompt
from age_study.worksheet.answer_key import true_worksheet
from age_study.worksheet.check_answer_key import SNAPSHOTS_PATH, load_snapshots
from age_study.worksheet.examples import pick_examples, render_worksheet
from age_study.worksheet.grade import grade_worksheet
from age_study.worksheet.parse import parse_worksheet
from age_study.worksheet.prompts import build_prompt
from age_study.worksheet import smoke_test


CLEAN = """U -> lane 3: car 1: [-12, -1] -> [-11, 0], covers 0? yes => UNSAFE
S -> lane 2: no cars => SAFE
D -> lane 1: no cars => SAFE
Answer: S"""
MESSY = """
 u-> LANE 3 : CAR : ( -12 , -1 ) -> [ -11 , +0 ], COVERS 0 ? YeS => unsafe

 s ->lane 2: NO   CARS=> safe
 d->lane 1: no cars => SAFE
 aNsWeR : s
"""
BROKEN = (
    ("Answer: X", ["Line 1: expected a move or Answer: U/S/D.",
                   "Expected exactly U, S, D, Answer in that order."]),
    (CLEAN.replace("[-12, -1]", "[-12, -1)"), ["Line 1: invalid car entry for U."]),
    ("", ["Expected exactly U, S, D, Answer in that order."]),
    (None, ["Expected text."]),
)


class WorksheetExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshots = list(load_snapshots(SNAPSHOTS_PATH))
        cls.train = [row for row in cls.snapshots if row["split"] == "train"]

    def test_prompt_preserves_original_and_adds_mode_and_examples(self):
        observation = self.train[0]["observation"]
        examples = pick_examples(self.train[1:])
        for mode in ("worksheet", "thinking"):
            prompt = build_prompt(observation, mode, examples)
            original = original_prompt(observation, thinking=(mode == "thinking"))
            prefix, closing = original.rsplit("\n\n", 1)
            self.assertEqual(prompt.split("\n\nWorksheet instructions", 1)[0], prefix)
            for line in closing.splitlines():
                self.assertNotIn(line, prompt)
            self.assertIn("Prefer U if safe, else S, else D.", prompt)
            self.assertIn("You may think freely" if mode == "thinking" else "Reply with only", prompt)
            self.assertIn("\n\n".join(examples), prompt)
        with self.assertRaises(ValueError):
            build_prompt(observation, "unknown")

    def test_report_marker_never_reaches_chat_payload(self):
        for variant in collect_calls.WORKSHEET_VARIANTS:
            snapshot = self.train[0]
            job = collect_calls.worksheet_job(snapshot, variant, self.train)
            with self.subTest(variant=variant), patch.object(
                collect_calls, "post", return_value=(None, "fake", 0)
            ) as post:
                collect_calls.run_worksheet_job(job, snapshot, "http://unused")
                sent = post.call_args.args[2]["messages"][0]["content"]
                self.assertNotIn("[END OF AKASH'S ORIGINAL PROMPT", sent)

    def test_examples_require_a_slow_car_in_a_destination_lane(self):
        def snapshot(name, *cars):
            return {"id": name, "seed": 0, "split": "train", "observation": {
                "state": {"player_states": 2, "car_states": cars},
            }}

        fast_collision = (3, -24, "right", 24, 23)
        unrelated_slow = (8, 3, "right", 3, 11)
        relevant_slow = (2, 3, "right", 3, 11)
        unsafe = snapshot("unsafe", fast_collision, unrelated_slow)
        slow = snapshot("slow", relevant_slow)
        other = snapshot("other")
        with self.assertRaisesRegex(ValueError, "slow car in a destination lane"):
            pick_examples([unsafe, other], n=2)
        with self.assertRaisesRegex(ValueError, "both"):
            pick_examples([unsafe, slow], n=1)
        examples = pick_examples([unsafe, slow, other], n=2)
        self.assertTrue(examples[0].startswith("TRAIN example unsafe "))
        self.assertTrue(examples[1].startswith("TRAIN example slow "))
        both = snapshot("both", fast_collision, relevant_slow)
        self.assertTrue(pick_examples([unsafe, slow, both], n=1)[0].startswith("TRAIN example both "))

    def test_examples_are_deterministic_and_reject_any_non_train_row(self):
        examples = pick_examples(self.train, n=3, seed=0)
        self.assertEqual(examples, pick_examples(self.train, n=3, seed=0))
        self.assertEqual(len(set(examples)), 3)
        first = examples[0].splitlines()[2:]
        self.assertEqual(parse_worksheet("\n".join(first))["lines"][0]["safety"], "UNSAFE")
        for split in ("val", "test"):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "TRAIN"):
                pick_examples([*self.train, dict(self.train[0], split=split)])

    def test_parse_clean_messy_and_broken(self):
        clean = parse_worksheet(CLEAN)
        self.assertTrue(clean["format_ok"])
        self.assertEqual(parse_worksheet(MESSY), clean)
        for text, errors in BROKEN:
            with self.subTest(text=text):
                result = parse_worksheet(text)
                self.assertFalse(result["format_ok"])
                self.assertEqual(result["errors"], errors)

    def test_grade_correct_and_deviations(self):
        obs = {"state": {"player_states": 2, "car_states": [(3, -4, "right", 4, 11)]}}
        truth = true_worksheet(obs)
        correct = render_worksheet(truth)
        grades = grade_worksheet(parse_worksheet(correct), truth)
        self.assertEqual(grades, dict(format_ok=True, span_accuracy=1.0, safety_accuracy=1.0,
                                      answer_follows_own_lines=True, answer_matches_truth_rule=True))
        wrong = correct.replace("[-11, 0]", "[-11, 1]").replace("UNSAFE", "SAFE")
        grades = grade_worksheet(parse_worksheet(wrong), truth)
        self.assertEqual(grades, dict(format_ok=True, span_accuracy=2/3, safety_accuracy=2/3,
                                      answer_follows_own_lines=False, answer_matches_truth_rule=True))

    def test_collection_variants_and_tokens(self):
        snap = self.train[0]
        for variant in collect_calls.WORKSHEET_VARIANTS:
            with self.subTest(variant=variant):
                job = collect_calls.worksheet_job(snap, variant, self.train)
                self.assertNotIn(f'TRAIN example {snap["id"]}', job["prompt"])
                message = {"content": "\n" + CLEAN, "reasoning_content": " trace "}
                response = {"choices": [{"message": message}], "usage": {
                    "completion_tokens": 99, "prompt_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": 6}}}
                with patch.object(collect_calls, "post", return_value=(response, None, 0.3)) as post:
                    record = collect_calls.run_worksheet_job(job, snap, "http://unused")
                payload = post.call_args.args[2]
                thinking = variant.startswith("thinking")
                self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": thinking})
                self.assertEqual(payload["max_tokens"], (collect_calls.THINKING_BUDGET if variant.startswith("thinking_budget")
                                                         else 8192 if thinking else 512))
                self.assertEqual((payload["temperature"], payload["top_p"], payload["seed"]),
                                 (0.6, 0.95, 7))
                self.assertEqual(record["raw_content"], message["content"])
                self.assertEqual(record["raw_reasoning"], " trace ")
                self.assertEqual(record["parse"], parse_worksheet(CLEAN))
                self.assertEqual((record["completion_tokens"], record["prompt_tokens"],
                                  record["reasoning_tokens"], record["latency_s"]), (99, 50, 6, 0.3))

    def test_collection_defaults_to_test_resumes_and_protects_outputs(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            out = Path(temporary) / "worksheet.jsonl"
            argv = ["collect_calls", "worksheet", "--variant", "worksheet",
                    "--out", str(out), "--limit", "1"]
            with patch("sys.argv", argv), patch.object(
                    collect_calls, "chat", return_value=(None, "canned failure", 0.3)) as chat:
                collect_calls.main()
                collect_calls.main()
            chat.assert_called_once()
            record, = collect_calls.load_jsonl(out)
            self.assertEqual(record["split"], "test")
            self.assertEqual(record["error"], "canned failure")
            for filename in ("calls.jsonl", "interrupts.jsonl", "alias.jsonl"):
                dest = Path(temporary) / filename
                if filename == "alias.jsonl":
                    dest.symlink_to(Path(temporary) / "calls.jsonl")
                with patch("sys.argv", argv + ["--out", str(dest)]), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as failure:
                        collect_calls.main()
                    self.assertEqual(failure.exception.code, 2)
                self.assertFalse(dest.exists())

    def test_smoke_fake_runs_all_variants_on_train(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()) as stdout:
            smoke_test.main(["--fake", "--variant", "all", "--out-dir", temporary])
            for variant in collect_calls.WORKSHEET_VARIANTS:
                self.assertIn(f"{variant}: 4/5 parsed, 4/5 format_ok", stdout.getvalue())
                with (Path(temporary) / f"{variant}.jsonl").open() as records:
                    rows = [json.loads(line) for line in records]
                self.assertEqual(len(rows), 5)
                self.assertTrue(all(row["fake"] and row["split"] == "train" for row in rows))
                self.assertLess(rows[0]["grade"]["span_accuracy"], 1)
                self.assertLess(rows[1]["grade"]["safety_accuracy"], 1)
                self.assertFalse(rows[2]["grade"]["answer_follows_own_lines"])
                self.assertFalse(rows[4]["grade"]["format_ok"])
                self.assertEqual(rows[4]["category"], "malformed")
                self.assertTrue(rows[4]["retried"])
                self.assertIn("retried=20.0%", stdout.getvalue())
                self.assertIn("malformed=1", stdout.getvalue())
