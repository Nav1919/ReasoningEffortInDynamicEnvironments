"""Guard the isolated anticipation snapshot bank and its atomic JSONL export.

Run python -m unittest discover -s anticipate/tests -p test_snapshot_bank.py.
Uses temporary files, a real seeded simulator, and a substituted bank builder.
No model calls are needed.
"""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from realtimegym.environments.freeway import seed_mapping

from anticipate import make_snapshots


class SnapshotBankTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.seed_map = Path(folder.name) / "seed-map.json"
        self.output = Path(folder.name) / "output" / "snapshots.jsonl"
        pinned = {seed for row in seed_mapping.values() for seed in row.values()}
        fresh = (seed for seed in range(100_000, 101_000) if seed not in pinned)
        self.mapping = {
            difficulty: {str(selector): next(fresh) for selector in make_snapshots.FINAL_SEEDS}
            for difficulty in make_snapshots.DIFFICULTIES
        }

    def write_seed_map(self):
        self.seed_map.write_text(json.dumps(self.mapping), encoding="utf-8")

    def run_main(self):
        with patch.object(sys, "argv", [
            "make_snapshots", "--seed-map", str(self.seed_map), "--out", str(self.output),
        ]):
            make_snapshots.main()

    def test_requires_each_difficulty_and_selector(self):
        for mutate in (
            lambda mapping: mapping.pop("H"),
            lambda mapping: mapping["H"].pop("15"),
            lambda mapping: mapping["H"].update({"7": 65_000}),
        ):
            with self.subTest(mutate=mutate):
                mapping = {difficulty: row.copy() for difficulty, row in self.mapping.items()}
                mutate(mapping)
                self.seed_map.write_text(json.dumps(mapping), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "selectors 8 through 15"):
                    make_snapshots.load_seed_map(self.seed_map)

    def test_rejects_types_ranges_duplicates_and_pinned_seeds(self):
        pinned_seed = next(iter(next(iter(seed_mapping.values())).values()))
        examples = [
            (True, "unsigned 32-bit"), ("1234", "unsigned 32-bit"),
            (-1, "unsigned 32-bit"), (2**32, "unsigned 32-bit"),
            (self.mapping["E"]["8"], "distinct and disjoint"),
            (pinned_seed, "distinct and disjoint"),
        ]
        for bad_seed, message in examples:
            with self.subTest(bad_seed=bad_seed):
                self.mapping["H"]["9"] = bad_seed
                self.write_seed_map()
                with self.assertRaisesRegex(ValueError, message):
                    make_snapshots.load_seed_map(self.seed_map)

    def test_requires_explicit_raw_seed_for_final_selector(self):
        with self.assertRaisesRegex(ValueError, "explicit actual_seed"):
            make_snapshots.open_start("E", 8)
        raw = self.mapping["E"]["8"]
        first, first_seed = make_snapshots.open_start("E", 8, "S", actual_seed=raw)
        second, second_seed = make_snapshots.open_start("E", 8, "S", actual_seed=raw)
        self.assertEqual((first_seed, second_seed), (raw, raw))
        self.assertEqual(first.game_turn, 1)
        self.assertEqual(first.cars, second.cars)
        self.assertEqual(first.pos, second.pos)

    def test_publishes_only_after_full_jsonl_is_written(self):
        self.write_seed_map()
        records = [{"id": "example-a"}, {"id": "example-b"}]
        real_link = make_snapshots.os.link

        def observe_link(staged, final):
            self.assertFalse(final.exists())
            self.assertEqual([json.loads(line) for line in staged.read_text().splitlines()], records)
            real_link(staged, final)

        with patch.object(make_snapshots, "build", return_value=records) as build, patch.object(
            make_snapshots.os, "link", side_effect=observe_link,
        ):
            self.run_main()
        self.assertEqual(build.call_args.kwargs["env_seeds"], make_snapshots.FINAL_SEEDS)
        self.assertEqual({build.call_args.kwargs["split_for"](s) for s in make_snapshots.FINAL_SEEDS}, {"test"})
        self.assertEqual([json.loads(line) for line in self.output.read_text().splitlines()], records)
        self.assertEqual(set(self.output.parent.iterdir()), {self.output})

    def test_rejects_existing_output_without_starting_builder(self):
        self.write_seed_map()
        self.output.parent.mkdir()
        self.output.write_text("existing\n", encoding="utf-8")
        with patch.object(make_snapshots, "build") as build, redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as stopped:
                self.run_main()
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("already exists", stderr.getvalue())
        build.assert_not_called()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing\n")

    def test_serialization_failure_leaves_no_public_or_staged_file(self):
        self.write_seed_map()
        with patch.object(make_snapshots, "build", return_value=[{"id": "first"}, object()]):
            with self.assertRaises(TypeError):
                self.run_main()
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.output.parent.iterdir()), [])
