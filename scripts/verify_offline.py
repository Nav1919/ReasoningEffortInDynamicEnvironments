# Discover the maintained offline suites and report each result independently.
# Run from the full project environment, with the pinned historical smoke
# runtime passed separately. Returns a failing status on missing or failed suites.
# Verification: docs/offline-verification-baseline.md and
# https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/70.
# Added regression coverage: tests/test_offline_verifier.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/74).

"""Run all maintained offline Freeway suites and print per-suite results.

Usage: python scripts/verify_offline.py --smoke-python .venv-smoke/bin/python
See docs/testing.md for dependencies and the historical smoke source path.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "root": ".",
    "decision-model": "tests",
    "observation-age": "age_study/tests",
    "worksheet": "age_study/worksheet/tests",
    "anticipatory": "anticipate/tests",
    "diagnose-then-fix": "dtf/tests",
    "frozen-baselines": "train_efficient_reasoning/tests",
    "historical-smoke": "tests",
}


def test_files(suite):
    directory = ROOT / SUITES[suite]
    names = sorted(path.name for path in directory.glob("test_*.py"))
    if suite == "historical-smoke":
        return [name for name in names if name == "test_freeway_smoke.py"]
    exclude = {"root": "test_local_model.py", "decision-model": "test_freeway_smoke.py"}
    return [name for name in names if name != exclude.get(suite)]


class OfflineResult(unittest.TextTestResult):
    """Count tests that actually reached unittest's success handler."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = 0

    def addSuccess(self, test):
        self.passed += 1
        super().addSuccess(test)


def run_suite(suite):
    sys.path.insert(0, str(ROOT))
    loader = unittest.TestLoader()
    tests = unittest.TestSuite()
    empty = []
    for name in test_files(suite):
        # One pattern per file avoids recursing into sibling test packages
        # during root discovery and keeps the smoke fixture on its own runtime.
        if suite == "root":
            discovered = loader.loadTestsFromName(Path(name).stem)
        else:
            discovered = loader.discover(str(ROOT / SUITES[suite]), pattern=name)
        if not discovered.countTestCases():
            empty.append(name)
        tests.addTest(discovered)

    collected = tests.countTestCases()
    if not collected or empty:
        print(f"{suite}: zero tests collected in {', '.join(empty) or SUITES[suite]}",
              file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2, resultclass=OfflineResult).run(tests)
    print(
        f"{suite}: collected={collected} ran={result.testsRun} passed={result.passed} "
        f"failures={len(result.failures)} errors={len(result.errors)} "
        f"skipped={len(result.skipped)} expected_failures={len(result.expectedFailures)} "
        f"unexpected_successes={len(result.unexpectedSuccesses)}",
        flush=True,
    )
    return int(not result.wasSuccessful() or result.testsRun != collected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-python", default=sys.executable,
                        help="Python 3.13.5 interpreter with the historical smoke dependencies")
    parser.add_argument("--smoke-pythonpath",
                        help="override PYTHONPATH for smoke, for example the pinned upstream src directory")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--suite", choices=SUITES)
    selection.add_argument("--standard-only", action="store_true",
                           help="run the standard suites after smoke has run separately")
    args = parser.parse_args()
    if args.suite:
        return run_suite(args.suite)

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", SDL_VIDEODRIVER="dummy",
               SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    failed = []
    for suite in SUITES:
        smoke = suite == "historical-smoke"
        if smoke and args.standard_only:
            continue
        interpreter = args.smoke_python if smoke else sys.executable
        suite_env = env.copy()
        if smoke and args.smoke_pythonpath is not None:
            suite_env["PYTHONPATH"] = args.smoke_pythonpath
        print(f"\n--- {suite} ---", flush=True)
        try:
            completed = subprocess.run(
                [interpreter, str(Path(__file__).resolve()), "--suite", suite],
                cwd=ROOT, env=suite_env, check=False,
            )
            if completed.returncode:
                failed.append(suite)
        except OSError as exc:
            print(f"{suite}: {exc}", file=sys.stderr)
            failed.append(suite)
    if failed:
        print("Suites requiring attention: " + ", ".join(failed), file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
