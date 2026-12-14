# Validate setup.sh checkout handling in temporary directories with a fake Git
# executable. These tests do not create repositories or contact the network.
# Run: python -m unittest discover -s tests -p test_setup.py -v

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "setup.sh"
UPSTREAM = "https://github.com/SALT-NLP/RealtimeGym.git"


class SetupTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="freeway setup ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.script = self.root / "setup.sh"
        shutil.copyfile(SOURCE, self.script)
        self.checkout = self.root / "external" / "RealtimeGym"
        self.events = self.root / "git-events"
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        fake = bin_dir / "git"
        fake.write_text(
            '#!/bin/sh\n'
            'case "$1" in\n'
            '  clone) printf "clone|%s|%s\\n" "$2" "$3" >> "$EVENTS"; mkdir "$3";;\n'
            '  -C)\n'
            '    printf "%s|%s\\n" "$3" "$2" >> "$EVENTS"\n'
            '    case "$3" in\n'
            '      rev-parse) [ "$CHECKOUT_IS_GIT" = yes ];;\n'
            '      remote) printf "%s\\n" "$SOURCE_ORIGIN";;\n'
            '      *) exit 99;;\n'
            '    esac;;\n'
            '  *) exit 99;;\n'
            'esac\n'
        )
        fake.chmod(0o755)
        self.env = {
            **os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
            "EVENTS": str(self.events), "CHECKOUT_IS_GIT": "yes", "SOURCE_ORIGIN": UPSTREAM,
        }

    def run_setup(self, **overrides):
        return subprocess.run(
            ["bash", str(self.script)], cwd=self.root, env={**self.env, **overrides},
            capture_output=True, text=True, timeout=10, check=False,
        )

    def test_missing_checkout_is_cloned_then_matching_origin_is_reused(self):
        clone = self.run_setup()
        self.assertEqual(clone.returncode, 0, clone.stderr)
        self.assertTrue(self.checkout.is_dir())
        self.assertEqual(self.events.read_text().splitlines(), [f"clone|{UPSTREAM}|{self.checkout}"])

        reuse = self.run_setup()
        self.assertEqual(reuse.returncode, 0, reuse.stderr)
        self.assertIn("already cloned", reuse.stdout)
        self.assertEqual(self.events.read_text().splitlines(), [
            f"clone|{UPSTREAM}|{self.checkout}", f"rev-parse|{self.checkout}", f"remote|{self.checkout}",
        ])

    def test_existing_checkout_with_wrong_origin_is_preserved_and_rejected(self):
        self.checkout.mkdir(parents=True)
        marker = self.checkout / "user-file"
        marker.write_text("keep")
        result = self.run_setup(SOURCE_ORIGIN="https://example.invalid/other.git")
        self.assertEqual(result.returncode, 1)
        self.assertIn("https://example.invalid/other.git", result.stderr)
        self.assertIn(UPSTREAM, result.stderr)
        self.assertEqual(marker.read_text(), "keep")
        self.assertEqual(self.events.read_text().splitlines(), [
            f"rev-parse|{self.checkout}", f"remote|{self.checkout}",
        ])

    def test_non_git_checkout_is_preserved_and_rejected(self):
        self.checkout.mkdir(parents=True)
        marker = self.checkout / "user-file"
        marker.write_text("keep")
        result = self.run_setup(CHECKOUT_IS_GIT="no")
        self.assertEqual(result.returncode, 1)
        self.assertIn("is not a Git repository", result.stderr)
        self.assertEqual(marker.read_text(), "keep")
        self.assertEqual(self.events.read_text().splitlines(), [f"rev-parse|{self.checkout}"])
