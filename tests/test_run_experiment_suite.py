# Validate decision_model_experiments/run_experiment_suite.py.
# Synthetic episodes and stubbed child runs check seed matching, distributions, CLI
#   forwarding, and output separation.
# Run: python -m unittest discover -s tests -p test_run_experiment_suite.py -v
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58,
#   https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/59

# Offline checks for the matched agent suite. They stub the episode runner,
# so they do not call Ollama and they are not a model score.
import argparse
import json
import tempfile
import unittest
from pathlib import Path

from decision_model_experiments.experiment_runner import (
    EXPERIMENT_MODES,
    build_arg_parser,
    parse_args,
)
from decision_model_experiments.run_experiment_suite import (
    DEFAULT_EXPERIMENTS,
    build_comparison,
    build_episode_argv,
    episode_log_path,
    format_number,
    main,
    observation_player_y,
    parse_suite_args,
    player_y_points,
    runner_defaults,
)


SENTINEL = "FULL_EPISODE_CONTEXT_SENTINEL"


def _response(action, probabilities):
    if probabilities is None:
        return None
    return {
        "answers": {
            "action": {
                "type": "choice",
                "choice": action,
                "probabilities": probabilities,
            },
        },
    }


def _step(turn, before_y, after_y, action="U", probabilities=None):
    after = {} if after_y is None else {"state": {"player_states": after_y}}
    return {
        "turn": turn,
        "action": action,
        "context": SENTINEL,
        "observation_before": {"state": {"player_states": before_y}},
        "observation_after": after,
        "actor_result": {
            "prompt": SENTINEL,
            "response": _response(action, probabilities),
        },
        "score": 100 - turn,
    }


def _episode(experiment, seed, score, steps, initial_y=0, real_seed=1000, error=None):
    return {
        "requested_seed": seed,
        "real_seed": real_seed,
        "settings": {"experiment": experiment, "seed": seed, "context_mode": experiment},
        "initial_observation": {"state": {"player_states": initial_y}, "context": SENTINEL},
        "steps": steps,
        "summary": {
            "final_score": score,
            "turns": len(steps),
            "collisions": 0,
            "success": False,
            "error": error,
        },
    }


def _run(experiment, seed, episode, status="completed", error=None, log_path="logs/episode.json"):
    return {
        "experiment": experiment,
        "seed": seed,
        "log_path": log_path,
        "status": status,
        "error": error,
        "episode": episode,
    }


class MeasurementTests(unittest.TestCase):
    def test_player_y_uses_the_row_after_each_action(self):
        episode = _episode("state", 0, 90, [
            _step(1, before_y=0, after_y=2),
            _step(2, before_y=2, after_y=None),
            _step(4, before_y=7, after_y=4),
        ])
        points = player_y_points(episode)
        self.assertEqual(
            [(point["turn"], point["player_y"], point["source"]) for point in points],
            [(0, 0, "initial_observation"), (1, 2, "observation_after"), (4, 4, "observation_after")],
        )

    def test_player_y_reads_the_same_field_as_the_runner(self):
        class Scalar:
            def item(self):
                return 4

        self.assertEqual(observation_player_y({"state": {"player_states": Scalar()}}), 4)
        self.assertIsNone(observation_player_y({}))
        self.assertIsNone(observation_player_y({"state": {}}))

    def test_scores_stay_inside_their_environment_seed(self):
        runs = [
            _run("state", 0, _episode("state", 0, 10, [])),
            _run("advisor", 0, _episode("advisor", 0, 12, [])),
            _run("state", 1, _episode("state", 1, 90, [], real_seed=1001)),
            _run("advisor", 1, _episode("advisor", 1, 80, [], real_seed=1001)),
        ]
        comparison = build_comparison(runs, ["state", "advisor"], [0, 1])
        groups = {group["seed"]: group for group in comparison["rewards_by_seed"]}
        self.assertEqual(
            [agent["final_score"] for agent in groups[0]["agents"]],
            [10, 12],
        )
        self.assertEqual(
            [agent["final_score"] for agent in groups[1]["agents"]],
            [90, 80],
        )
        self.assertFalse(groups[0]["real_seed_mismatch"])
        self.assertEqual(comparison["excluded_runs"], [])

    def test_a_mismatched_seed_is_left_out_of_the_score_group(self):
        mismatched = _episode("state", 4, 12345, [])
        runs = [
            _run("state", 0, mismatched),
            _run("advisor", 0, _episode("advisor", 0, 12, [])),
        ]
        comparison = build_comparison(runs, ["state", "advisor"], [0])
        state = comparison["rewards_by_seed"][0]["agents"][0]
        self.assertFalse(state["available"])
        self.assertIsNone(state["final_score"])
        self.assertEqual(comparison["rewards_by_seed"][0]["agents"][1]["final_score"], 12)
        self.assertEqual(comparison["excluded_runs"][0]["experiment"], "state")

    def test_mean_probability_ignores_steps_without_a_distribution(self):
        episode = _episode("state", 0, 50, [
            _step(1, 0, 1, action="U", probabilities={"U": 1, "D": 0, "S": 0}),
            _step(2, 1, 2, action="S", probabilities=None),
            _step(3, 2, 2, action="S", probabilities={"U": 0, "D": 0, "S": 1}),
        ])
        runs = [_run("state", 0, episode)]
        agent = build_comparison(runs, ["state"], [0])["move_distributions_by_seed"][0]["agents"][0]
        self.assertEqual(agent["mean_probability"], {"U": 0.5, "D": 0.0, "S": 0.5})
        self.assertEqual(agent["probabilities_available"], 2)
        self.assertEqual(agent["chosen_counts"], {"U": 1, "D": 0, "S": 2})
        self.assertEqual(agent["steps"], 3)
        self.assertEqual(
            build_comparison(runs, ["state"], [0])["move_distributions_by_seed"][0]["figure_measure"],
            "mean_probability",
        )

    def test_chosen_share_is_used_when_no_probabilities_were_logged(self):
        episode = _episode("observer", 0, 40, [
            _step(1, 0, 1, action="U"),
            _step(2, 1, 2, action="U"),
            _step(3, 2, 2, action="S"),
        ])
        group = build_comparison(
            [_run("observer", 0, episode)], ["observer"], [0],
        )["move_distributions_by_seed"][0]
        self.assertEqual(group["figure_measure"], "chosen_share")
        self.assertEqual(group["agents"][0]["chosen_counts"]["U"], 2)
        self.assertIsNone(group["agents"][0]["mean_probability"]["U"])

    def test_different_real_seeds_are_flagged_and_both_scores_remain(self):
        runs = [
            _run("state", 0, _episode("state", 0, 10, [], real_seed=1000)),
            _run("advisor", 0, _episode("advisor", 0, 30, [], real_seed=1001)),
        ]
        group = build_comparison(runs, ["state", "advisor"], [0])["rewards_by_seed"][0]
        self.assertTrue(group["real_seed_mismatch"])
        self.assertEqual([agent["final_score"] for agent in group["agents"]], [10, 30])
        self.assertEqual(group["real_seeds"], [1000, 1001])


class EpisodeArgvTests(unittest.TestCase):
    def test_each_agent_is_one_individual_runner_invocation(self):
        settings = argparse.Namespace(
            model="qwen3:8b",
            decision_model="d1",
            model_seed=3,
            time_pressure=8,
            observer_tokens=32,
            thinking="off",
            board="structured",
            render=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            for experiment in EXPERIMENT_MODES:
                log_path = Path(directory) / f"{experiment}.json"
                argv = build_episode_argv(settings, experiment, 3, log_path)
                flags = [item for item in argv if item.startswith("--") and item.split("--", 1)[1] in EXPERIMENT_MODES]
                self.assertEqual(flags, [f"--{experiment}"])
                self.assertIn("--no-render", argv)
                parsed = parse_args(argv)
                self.assertEqual(parsed.experiment, experiment)
                self.assertEqual(parsed.seed, 3)
                self.assertEqual(parsed.model_seed, 3)
                self.assertEqual(parsed.thinking, "off")
                self.assertFalse(parsed.render)
                self.assertEqual(parsed.log_path, str(log_path))

    def test_render_flag_is_forwarded_when_the_suite_window_is_on(self):
        settings = argparse.Namespace(
            model="m", decision_model="d", model_seed=0, time_pressure=8,
            observer_tokens=8, thinking="on", board="full", render=True,
        )
        argv = build_episode_argv(settings, "generic", 1, "logs/new.json")
        self.assertIn("--render", argv)
        self.assertNotIn("--no-render", argv)

    def test_an_existing_episode_log_is_refused_by_the_runner_parser(self):
        settings = argparse.Namespace(
            model="m", decision_model="d", model_seed=0, time_pressure=8,
            observer_tokens=8, thinking="on", board="full", render=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "decision_model_state_seed0.json"
            log_path.write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit):
                parse_args(build_episode_argv(settings, "state", 0, log_path))

    def test_suite_defaults_match_the_runner_except_the_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = parse_suite_args([
                "--seeds", "0",
                "--results-dir", str(root / "results"),
                "--log-dir", str(root / "logs"),
            ])
        runner = runner_defaults()
        direct = build_arg_parser().parse_args(["--state"])
        self.assertEqual(suite.model, runner.model)
        self.assertEqual(suite.decision_model, runner.decision_model)
        self.assertEqual(suite.model_seed, direct.model_seed)
        self.assertEqual(suite.time_pressure, direct.time_pressure)
        self.assertEqual(suite.observer_tokens, direct.observer_tokens)
        self.assertEqual(suite.thinking, direct.thinking)
        self.assertEqual(suite.board, direct.board)
        self.assertEqual(list(suite.experiments), list(DEFAULT_EXPERIMENTS))
        self.assertNotIn("reasoning", suite.experiments)
        self.assertIn("reasoning", EXPERIMENT_MODES)
        self.assertFalse(suite.render)
        self.assertTrue(direct.render)

    def test_duplicate_seeds_and_existing_results_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "results"
            results.mkdir()
            with self.assertRaises(SystemExit):
                parse_suite_args(["--seeds", "0", "0", "--results-dir", str(results)])
            with self.assertRaises(SystemExit):
                parse_suite_args(["--seeds", "0", "--results-dir", str(results)])
            with self.assertRaises(SystemExit):
                parse_suite_args(["--seeds", "99"])


class SuiteRunTests(unittest.TestCase):
    def _paths(self, root):
        return root / "logs", root / "results"

    def test_suite_writes_comparisons_outside_the_episode_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_dir, results = self._paths(root)
            seen = []

            def stub(argv):
                seen.append(list(argv))
                parsed = parse_args(argv)
                self.assertEqual(Path(parsed.log_path).parent, log_dir.resolve())
                self.assertFalse(str(Path(parsed.log_path).resolve()).startswith(str(results.resolve())))
                probabilities = {"U": 0.25, "D": 0.25, "S": 0.5} if parsed.seed == 0 else {
                    "U": 0.75, "D": 0.15, "S": 0.1,
                }
                score = 10 if parsed.seed == 0 else 90
                return _episode(
                    parsed.experiment,
                    parsed.seed,
                    score,
                    [_step(1, 0, 1, action="U", probabilities=probabilities)],
                    real_seed=1000 + parsed.seed,
                )

            code = main([
                "--seeds", "0", "1",
                "--experiments", "state", "advisor",
                "--log-dir", str(log_dir),
                "--results-dir", str(results),
                "--no-render",
            ], run_episode=stub, stamp="teststamp")

            self.assertEqual(code, 0)
            self.assertEqual(len(seen), 4)
            self.assertTrue(all("--no-render" in argv for argv in seen))
            comparison = json.loads((results / "comparison.json").read_text(encoding="utf-8"))
            self.assertNotIn(SENTINEL, json.dumps(comparison))
            manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn(SENTINEL, json.dumps(manifest))
            for path in results.rglob("*"):
                if path.is_file():
                    self.assertNotIn(SENTINEL, path.read_text(encoding="utf-8"))
            groups = {group["seed"]: group for group in comparison["rewards_by_seed"]}
            self.assertEqual([agent["final_score"] for agent in groups[0]["agents"]], [10, 10])
            self.assertEqual([agent["final_score"] for agent in groups[1]["agents"]], [90, 90])
            reward_svg = (results / "figures" / "rewards_by_seed.svg").read_text(encoding="utf-8")
            self.assertIn('data-seed="0"', reward_svg)
            self.assertIn('data-seed="1"', reward_svg)
            self.assertIn('data-experiment="state"', reward_svg)
            self.assertIn('data-experiment="advisor"', reward_svg)
            self.assertIn('data-score="10"', reward_svg)
            self.assertIn('data-score="90"', reward_svg)
            self.assertNotIn('data-score="50"', reward_svg)
            player_svg = (results / "figures" / "player_y_seed_0.svg").read_text(encoding="utf-8")
            self.assertIn('data-experiment="state"', player_svg)
            self.assertIn('data-experiment="advisor"', player_svg)
            self.assertIn('data-player-y="1"', player_svg)
            self.assertNotIn("environment seed 1", player_svg)
            moves = {group["seed"]: group for group in comparison["move_distributions_by_seed"]}
            self.assertEqual(moves[0]["agents"][0]["mean_probability"]["U"], 0.25)
            self.assertEqual(moves[1]["agents"][0]["mean_probability"]["U"], 0.75)
            move_svg = (results / "figures" / "move_distribution_seed_0.svg").read_text(encoding="utf-8")
            self.assertIn('data-experiment="state"', move_svg)
            self.assertIn('data-experiment="advisor"', move_svg)
            self.assertIn('data-action="U"', move_svg)
            self.assertIn('data-value="0.25"', move_svg)
            self.assertNotIn('data-value="0.75"', move_svg)
            self.assertTrue((results / "player_y.csv").is_file())
            self.assertTrue((results / "rewards_by_seed.csv").is_file())
            self.assertTrue((results / "move_distributions.csv").is_file())
            self.assertEqual(manifest["settings"]["environment_seeds"], [0, 1])
            self.assertTrue(all(run["included_in_comparison"] for run in manifest["runs"]))

    def test_player_y_figure_breaks_the_line_across_a_missing_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_dir, results = self._paths(root)

            def stub(argv):
                parsed = parse_args(argv)
                return _episode(parsed.experiment, parsed.seed, 70, [
                    _step(1, 0, 1, probabilities={"U": 1, "D": 0, "S": 0}),
                    _step(4, 1, 4, probabilities={"U": 1, "D": 0, "S": 0}),
                ])

            main([
                "--seeds", "0",
                "--experiments", "state",
                "--log-dir", str(log_dir),
                "--results-dir", str(results),
            ], run_episode=stub, stamp="gaps")
            figure = (results / "figures" / "player_y_seed_0.svg").read_text(encoding="utf-8")
        self.assertEqual(figure.count("<polyline"), 1)
        self.assertIn('data-turn="4"', figure)
        self.assertIn('data-player-y="4"', figure)
        self.assertNotIn('data-turn="2"', figure)

    def test_failed_episode_keeps_its_logged_score_and_a_missing_log_adds_no_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_dir, results = self._paths(root)

            def stub(argv):
                parsed = parse_args(argv)
                episode = _episode(parsed.experiment, parsed.seed, 70, [
                    _step(1, 0, 1, probabilities={"U": 0.4, "D": 0.4, "S": 0.2}),
                ])
                if parsed.experiment == "advisor":
                    Path(parsed.log_path).write_text(json.dumps(episode), encoding="utf-8")
                    raise RuntimeError("model failed after the log was written")
                if parsed.experiment == "observer":
                    raise ConnectionError("no log")
                return episode

            code = main([
                "--seeds", "0",
                "--experiments", "state", "advisor", "observer",
                "--log-dir", str(log_dir),
                "--results-dir", str(results),
            ], run_episode=stub, stamp="failures")
            comparison = json.loads((results / "comparison.json").read_text(encoding="utf-8"))
            reward_svg = (results / "figures" / "rewards_by_seed.svg").read_text(encoding="utf-8")
            saved_log = episode_log_path(log_dir, "advisor", 0, "failures")
            self.assertEqual(code, 1)
            self.assertTrue(saved_log.is_file())
            agents = {agent["experiment"]: agent for agent in comparison["rewards_by_seed"][0]["agents"]}
            self.assertEqual(agents["state"]["final_score"], 70)
            self.assertEqual(agents["state"]["status"], "completed")
            self.assertEqual(agents["advisor"]["final_score"], 70)
            self.assertEqual(agents["advisor"]["status"], "failed")
            self.assertIn("RuntimeError", agents["advisor"]["error"])
            self.assertFalse(agents["observer"]["available"])
            self.assertIsNone(agents["observer"]["final_score"])
            self.assertIn(
                'data-seed="0" data-experiment="observer" data-missing="true"',
                reward_svg,
            )
            self.assertNotIn('data-experiment="observer" data-score="0"', reward_svg)

    def test_interrupt_saves_finished_episodes_and_stops_later_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_dir, results = self._paths(root)
            calls = []

            def stub(argv):
                parsed = parse_args(argv)
                calls.append((parsed.experiment, parsed.seed))
                episode = _episode(parsed.experiment, parsed.seed, 15, [
                    _step(1, 0, 1, probabilities={"U": 1, "D": 0, "S": 0}),
                ])
                if parsed.experiment == "advisor":
                    Path(parsed.log_path).write_text(json.dumps(episode), encoding="utf-8")
                    raise KeyboardInterrupt
                return episode

            with self.assertRaises(KeyboardInterrupt):
                main([
                    "--seeds", "0", "1",
                    "--experiments", "state", "advisor",
                    "--log-dir", str(log_dir),
                    "--results-dir", str(results),
                ], run_episode=stub, stamp="interrupt")
            comparison = json.loads((results / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(calls, [("state", 0), ("advisor", 0)])
            groups = {group["seed"]: group for group in comparison["rewards_by_seed"]}
            self.assertEqual(groups[0]["agents"][0]["final_score"], 15)
            self.assertEqual(groups[0]["agents"][1]["final_score"], 15)
            self.assertEqual(groups[0]["agents"][1]["status"], "failed")
            self.assertFalse(groups[1]["agents"][0]["available"])
            self.assertIsNone(groups[1]["agents"][0]["final_score"])
            self.assertTrue((results / "figures" / "player_y_seed_1.svg").is_file())

    def test_existing_results_directory_and_existing_log_do_not_start_episodes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_dir, results = self._paths(root)
            results.mkdir()
            calls = []

            def stub(argv):
                calls.append(argv)
                raise AssertionError("episode runner should not start")

            with self.assertRaises(SystemExit):
                main([
                    "--seeds", "0",
                    "--experiments", "state",
                    "--log-dir", str(log_dir),
                    "--results-dir", str(results),
                ], run_episode=stub, stamp="blocked")
            self.assertEqual(calls, [])

            results.rmdir()
            log_dir.mkdir()
            episode_log_path(log_dir, "state", 0, "blocked").write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit):
                main([
                    "--seeds", "0",
                    "--experiments", "state",
                    "--log-dir", str(log_dir),
                    "--results-dir", str(results),
                ], run_episode=stub, stamp="blocked")
            self.assertEqual(calls, [])
            self.assertFalse(results.exists())

    def test_chosen_share_figure_states_its_measure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_dir, results = self._paths(root)

            def stub(argv):
                parsed = parse_args(argv)
                return _episode(parsed.experiment, parsed.seed, 40, [
                    _step(1, 0, 1, action="U"),
                    _step(2, 1, 2, action="U"),
                    _step(3, 2, 2, action="S"),
                ])

            main([
                "--seeds", "2",
                "--experiments", "generic",
                "--log-dir", str(log_dir),
                "--results-dir", str(results),
            ], run_episode=stub, stamp="shares")
            figure = (results / "figures" / "move_distribution_seed_2.svg").read_text(encoding="utf-8")
            comparison = json.loads((results / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(comparison["move_distributions_by_seed"][0]["figure_measure"], "chosen_share")
        self.assertIn('data-measure="chosen_share"', figure)
        self.assertIn(f'data-value="{format_number(2 / 3)}"', figure)
        self.assertIn('data-action="U"', figure)
        self.assertIn('data-action="S"', figure)


if __name__ == "__main__":
    unittest.main()
