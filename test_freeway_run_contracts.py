"""Check the original Freeway runners' outputs, timing, and response boundaries.

Run python -m unittest test_freeway_run_contracts -v from the repository root.
The scripted and diagnostic checks use the pinned simulator. The asynchronous
checks use a synthetic game, a virtual clock, and scripted worker replies.
No model service is contacted and all generated logs stay in temporary folders.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import diagnose_freeway
import run_model_freeway
import run_scripted_freeway
from replay_freeway import replay


def completion(action, reason="stop"):
    return {"message": {"content": action}, "done_reason": reason}


class Clock:
    """Advance only on a scheduler sleep or a blocking worker result."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class Worker:
    """Provide replies at scripted times without starting real threads."""

    def __init__(self, clock, replies):
        self.clock = clock
        self.replies = iter(replies)
        self.shutdown_calls = []

    def submit(self, function, payload, probe_delay):
        ready, response, error = next(self.replies)
        start = self.clock.now

        def result():
            self.clock.now = max(ready, self.clock.now)
            return response, error, start, ready

        return SimpleNamespace(done=lambda: self.clock.now >= ready, result=result)

    def shutdown(self, wait):
        self.shutdown_calls.append(wait)


class ThreeTurnGame:
    """Record applied actions, with an optional short terminal horizon."""

    def __init__(self, horizon=3):
        self.horizon = horizon
        self.game_turn = 0
        self.reward = 100
        self.actions = []

    def reset(self):
        return self.observe(), False

    def observe(self):
        return {
            "state": {"player_states": self.actions.count("U"), "car_states": []},
            "state_string": "fixture",
            "game_turn": self.game_turn,
        }

    def step(self, action):
        self.actions.append(action)
        self.game_turn += 1
        self.reward -= 1
        done = self.game_turn == self.horizon
        return {} if done else self.observe(), done, self.reward, False

    def summary(self):
        pass


class AsyncRunnerTests(unittest.TestCase):
    def run_episode(self, game, replies):
        clock = Clock()
        worker = Worker(clock, replies)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "episode.json"
            args = ["run_model_freeway.py", "--probe-delay", "0",
                    "--tick-seconds", "0.25", "--log-path", str(log)]
            with (
                patch.object(run_model_freeway, "__file__", str(root / "runner.py")),
                patch.object(run_model_freeway, "time", clock),
                patch.object(run_model_freeway, "ThreadPoolExecutor", return_value=worker),
                patch.object(run_model_freeway.realtimegym, "make", return_value=(game, 1000, None)),
                patch.object(run_model_freeway, "post_json") as post,
                patch("sys.argv", args),
                redirect_stdout(io.StringIO()),
            ):
                run_model_freeway.main()
                post.assert_not_called()
            return json.loads(log.read_text()), worker

    def test_waiting_reply_applies_once_and_late_reply_is_saved_without_acting(self):
        game = ThreeTurnGame()
        episode, worker = self.run_episode(game, [
            (0.5, completion("U"), None),
            (2.0, completion("D"), None),
        ])

        self.assertEqual(game.actions, ["S", "U", "S"])
        first, late = episode["decisions"]
        self.assertEqual(first["status"], "applied")
        self.assertEqual(first["observation_age_turns"], 1)
        self.assertEqual(first["applied_turn"], 2)
        self.assertEqual(late["status"], "discarded_after_episode")
        self.assertEqual(late["parsed_action"], "D")
        self.assertNotIn("applied_turn", late)
        self.assertEqual(episode["steps"][2]["pending_decision_id"], late["id"])
        self.assertEqual(worker.shutdown_calls, [True])

    def test_truncated_action_falls_back_to_stay_and_remains_invalid_in_log(self):
        game = ThreeTurnGame(horizon=1)
        episode, _ = self.run_episode(game, [(0.0, completion("U", "length"), None)])

        self.assertEqual(game.actions, ["S"])
        recorded = episode["decisions"][0]
        self.assertEqual(recorded["response"], completion("U", "length"))
        self.assertIsNone(recorded["parsed_action"])
        self.assertEqual(recorded["fallback_action"], "S")
        self.assertEqual(recorded["executed_action"], "S")

    def test_existing_log_is_refused_before_model_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "episode.json"
            log.write_text("prior evidence")
            with (
                patch("sys.argv", ["run_model_freeway.py", "--log-path", str(log)]),
                patch.object(run_model_freeway, "post_json") as post,
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as stop,
            ):
                run_model_freeway.main()
            post.assert_not_called()
            self.assertEqual(stop.exception.code, 2)
            self.assertEqual(log.read_text(), "prior evidence")

    def test_transport_error_is_returned_for_recording(self):
        with patch.object(run_model_freeway, "post_json", side_effect=TimeoutError("no response")):
            response, error, start, end = run_model_freeway.request_action({}, None)
        self.assertIsNone(response)
        self.assertEqual(error, "TimeoutError: no response")
        self.assertGreaterEqual(end, start)


class SimulatorRunnerTests(unittest.TestCase):
    def test_scripted_entry_point_writes_a_replayable_always_up_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(run_scripted_freeway, "__file__", str(root / "runner.py")),
                redirect_stdout(io.StringIO()),
            ):
                run_scripted_freeway.main()
            logs = list((root / "logs").glob("scripted_freeway_*.json"))
            self.assertEqual(len(logs), 1)
            episode = json.loads(logs[0].read_text())
            self.assertEqual(episode["policy"], "always_up")
            self.assertTrue(episode["steps"][-1]["done"])
            self.assertEqual({step["action"] for step in episode["steps"]}, {"U"})
            verified = replay(episode)
            self.assertEqual(verified["verified_turns"], len(episode["steps"]))
            self.assertEqual(verified["collisions"], episode["summary"]["collisions"])

    def test_frozen_diagnostic_keeps_failures_and_uses_reachable_transitions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            replies = [(completion("S"), None, 0, 1)]
            replies += [(None, "TimeoutError: stopped", 1, 2)]
            replies += [(completion("U"), None, 2, 3)] * 11
            with (
                patch.object(diagnose_freeway, "__file__", str(root / "diagnostic.py")),
                patch.object(diagnose_freeway, "post_json", return_value={"details": "fixture"}),
                patch.object(diagnose_freeway, "request_action", side_effect=replies),
                redirect_stdout(io.StringIO()),
            ):
                diagnose_freeway.main()
            log, = (root / "logs").glob("controlled_freeway_*.json")
            trials = json.loads(log.read_text())["trials"]
            self.assertEqual(len(trials), 12)
            failed = trials[0]
            self.assertEqual(failed["error"], "TimeoutError: stopped")
            self.assertEqual(failed["fallback_action"], "S")
            self.assertEqual(failed["outcome"], failed["validated_transitions"]["S"])
            for trial in trials:
                self.assertEqual(trial["validated_transitions"]["U"]["collision"],
                                 trial["prefix"] == "UUU")
