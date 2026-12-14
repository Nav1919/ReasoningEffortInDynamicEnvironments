# Verify scripts/verify_offline.py discovery, outcomes, and isolation between
# interpreters using temporary test modules and mocked subprocess dispatch.
# Run: python -m unittest discover -s tests -p test_offline_verifier.py -v

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
import unittest
from unittest.mock import patch

from scripts import verify_offline

ROOT = Path(__file__).resolve().parents[1]


class VerifierDiscoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "scripts").mkdir()
        (self.root / "tests").mkdir()
        self.script = self.root / "scripts" / "verify_offline.py"
        shutil.copyfile(ROOT / "scripts" / "verify_offline.py", self.script)

    def fixture(self, path, source):
        (self.root / path).write_text(textwrap.dedent(source))

    def run_suite(self, suite):
        return subprocess.run(
            [sys.executable, str(self.script), "--suite", suite],
            cwd=self.root, capture_output=True, text=True, timeout=10, check=False,
        )

    def test_root_discovers_offline_modules_and_ignores_manual_ollama_probe(self):
        self.fixture("test_root_feature.py", """
            import unittest
            class Passes(unittest.TestCase):
                def test_passes(self):
                    self.assertTrue(True)
        """)
        self.fixture("test_local_model.py", "raise AssertionError('manual probe must not be imported')")
        self.fixture("tests/test_nested_feature.py", "raise AssertionError('run nested suites separately')")
        result = self.run_suite("root")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("root: collected=1 ran=1 passed=1 failures=0 errors=0 skipped=0", result.stdout)

    def test_historical_smoke_runs_only_in_its_own_suite(self):
        self.fixture("tests/test_freeway_smoke.py", """
            import unittest
            class Smoke(unittest.TestCase):
                def test_smoke(self):
                    self.fail('intentional smoke failure')
        """)
        self.fixture("tests/test_decision_example.py", """
            import unittest
            class Decision(unittest.TestCase):
                @unittest.skip("intentional skip")
                def test_skipped(self):
                    self.fail('skip was ignored')
                def test_passes(self):
                    self.assertTrue(True)
        """)
        offline, smoke = (self.run_suite(suite) for suite in ("decision-model", "historical-smoke"))
        self.assertEqual(offline.returncode, 0, offline.stderr)
        self.assertIn("collected=2 ran=2 passed=1 failures=0 errors=0 skipped=1", offline.stdout)
        self.assertEqual(smoke.returncode, 1, smoke.stderr)
        self.assertIn("collected=1 ran=1 passed=0 failures=1 errors=0 skipped=0", smoke.stdout)
        self.assertIn("intentional smoke failure", smoke.stderr)

    def test_one_empty_test_file_fails_even_with_other_discovered_tests(self):
        self.fixture("tests/test_has_case.py", """
            import unittest
            class Case(unittest.TestCase):
                def test_passes(self):
                    self.assertTrue(True)
        """)
        self.fixture("tests/test_empty.py", "# A helper-only file in the maintained test pattern.")
        result = self.run_suite("decision-model")
        self.assertEqual(result.returncode, 1)
        self.assertIn("zero tests collected in test_empty.py", result.stderr)
        self.assertNotIn("Ran 1 test", result.stderr)


class VerifierDispatchTests(unittest.TestCase):
    def test_all_suites_run_with_correct_runtime_even_after_a_failure(self):
        args = [str(verify_offline.__file__), "--smoke-python", "/offline/smoke-python",
                "--smoke-pythonpath", "/offline/realtimegym/src"]
        events = []

        def child(command, **kwargs):
            suite = command[-1]
            events.append((command, kwargs))
            if suite == "root":
                return subprocess.CompletedProcess(command, 1)
            if suite == "worksheet":
                raise OSError("interpreter unavailable")
            return subprocess.CompletedProcess(command, 0)

        with (patch.object(sys, "argv", args),
              patch.dict("os.environ", {"PYTHONPATH": "normal-path"}),
              patch.object(verify_offline.subprocess, "run", side_effect=child),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr):
            result = verify_offline.main()

        self.assertEqual(result, 1)
        self.assertIn("worksheet: interpreter unavailable", stderr.getvalue())
        self.assertIn("Suites requiring attention: root, worksheet", stderr.getvalue())
        self.assertEqual([command[-1] for command, _ in events], list(verify_offline.SUITES))
        for command, kwargs in events:
            with self.subTest(suite=command[-1]):
                smoke = command[-1] == "historical-smoke"
                self.assertEqual(command[0], "/offline/smoke-python" if smoke else sys.executable)
                expected_path = "/offline/realtimegym/src" if smoke else "normal-path"
                self.assertEqual(kwargs["env"]["PYTHONPATH"], expected_path)
                self.assertEqual(kwargs["env"]["SDL_VIDEODRIVER"], "dummy")
                self.assertEqual(kwargs["env"]["PYTHONDONTWRITEBYTECODE"], "1")
                self.assertEqual(kwargs["cwd"], ROOT)
