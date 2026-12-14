# Validate the frozen actor/advisor, single-episode runner, matched grid, and offline
#   plots.
# Synthetic model replies, real simulator replay, and temporary logs cover prompt
#   identity, retry and resume, terminal outcomes, and incomplete-grid plotting.
# Run: python -m unittest discover -s train_efficient_reasoning/tests -v
# Test PR: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/63

"""Offline tests using synthetic model responses and real simulator replay.

Run: python -m unittest train_efficient_reasoning.tests.test_baselines -v
Inputs: temporary files, real development maps, fake HTTP and in-process episodes.
Outputs: assertions only; no saved tests are represented as research results.
Covers actor/advisor APIs, frozen prompts, reveal freshness, outcome components,
failures, gzip replay, the 30-job grid, resume, and one episode at a time.
Implementation: ../actor.py, advisor.py, run_single_experiment.py,
run_baselines.py and create_plots.py. See ../README.md.
"""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decision_model_experiments.replay import ReplayTrace
from train_efficient_reasoning.actor import Actor
from train_efficient_reasoning.advisor import Advisor, PROMPT_SHA256 as ADVISOR_HASH
from train_efficient_reasoning import run_baselines as batch
from train_efficient_reasoning import run_single_experiment as single
from train_efficient_reasoning.create_plots import (
    BASELINE_WEIGHTS, FORMULA, PROMPT_WEIGHTS, create_plots, formula_value, weight_grid,
)


OBS = {"state_string": "REDUNDANT_DRAWING", "state": {
    "player_states": 2, "game_turn": 2, "car_states": [[3, -17, "right", 5, 8]],
}}
METADATA = {role: {"model": "qwen3:8b", "digest": "synthetic-test-only", "show": {}}
            for role in ("reasoner", "actor")}


def response(content="U", thinking="", done_reason="stop"):
    return {"message": {"content": content, "thinking": thinking},
            "done_reason": done_reason, "eval_count": 2, "prompt_eval_count": 10}


def agents(trace="synthetic " * 800, actor_hook=None, advisor_hook=None):
    """Fake generation, not an action policy offered to live runners."""
    def advise(endpoint, payload):
        if payload["think"]:
            if advisor_hook:
                return advisor_hook(payload)
            return response("", trace, "length")
        return response("S")  # Warmup only.

    def act(endpoint, payload):
        if payload["messages"][0]["content"] == "Return only S.":
            return response("S")
        return actor_hook(payload) if actor_hook else response("U")
    return Actor(transport=act), Advisor(transport=advise)


class AgentTests(unittest.TestCase):
    def test_actor_model_no_thinking_current_state_and_frozen_prompt(self):
        captured = []
        actor = Actor("actor-model", transport=lambda endpoint, payload: (captured.append(payload) or response("D")))
        original = copy.deepcopy(OBS)
        self.assertEqual(actor.act(OBS, "advice marker"), "D")
        p = captured[0]
        self.assertEqual(p["model"], "actor-model")
        self.assertFalse(p["think"])
        self.assertEqual(p["options"], {"temperature": .6, "seed": 0, "num_predict": 16, "num_ctx": 16384})
        prompt = p["messages"][0]["content"]
        for value in ("advice marker", '"player_states": 2', '-17', '3*(100-t) + y_max - 2*n_collisions'):
            self.assertIn(value, prompt)
        self.assertNotIn("REDUNDANT_DRAWING", prompt)
        self.assertNotIn("Past actions already taken", prompt)
        self.assertEqual(OBS, original)
        self.assertEqual(actor.last_action_source, "actor")
        with self.assertRaises(TypeError):
            Actor(prompt="override")

    def test_invalid_or_failed_actor_output_preserved(self):
        actor = Actor(transport=lambda e, p: response("I recommend U"))
        self.assertEqual(actor.act(OBS), "S")
        self.assertEqual(actor.last_action_source, "fallback")
        self.assertEqual(actor.last_result.content, "I recommend U")
        actor = Actor(transport=lambda e, p: (_ for _ in ()).throw(TimeoutError("synthetic timeout")))
        self.assertEqual(actor.act(OBS), "S")
        self.assertIn("TimeoutError", actor.last_result.error)

    def test_advisor_distinct_model_keeps_truncated_thinking(self):
        captured = []
        advisor = Advisor("advisor-model", transport=lambda e, p: (captured.append(p) or response("", "partial thought", "length")))
        self.assertEqual(advisor.think(OBS), "partial thought")
        p = captured[0]
        self.assertEqual(p["model"], "advisor-model")
        self.assertTrue(p["think"])
        self.assertEqual(p["options"]["num_predict"], 8192)
        self.assertIn('"player_states": 2', advisor.last_prompt)
        self.assertIn("- none", advisor.last_prompt)
        self.assertNotIn("- action=", advisor.last_prompt)
        self.assertIn("Do not infer that an action is good or bad solely because it appears in this history.", advisor.last_prompt)
        self.assertNotIn("tokens at a time", advisor.last_prompt)
        self.assertEqual(advisor.last_result.done_reason, "length")
        self.assertEqual(len(ADVISOR_HASH), 64)
        self.assertEqual(ADVISOR_HASH, "07ae3119e1ba039f88c18680f57aa7aa6ac5129e03d43c376f0e10f45417491b")
        with self.assertRaises(TypeError):
            Advisor(prompt="override")

    def test_reasoner_prompt_keeps_three_past_actions_as_outcomes(self):
        advisor = Advisor(transport=lambda e, p: response("", "lane check", "stop"))
        history = [
            {"action": "S", "y": 0, "collision": False},
            {"action": "U", "y": 0, "collision": False},
            {"action": "U", "y": 1, "collision": True},
            {"action": "D", "y": 0, "collision": False},
        ]
        self.assertEqual(advisor.think(OBS, history), "lane check")
        prompt = advisor.last_prompt
        self.assertLess(prompt.index("Past actions already taken"), prompt.index("Target at most 20 words"))
        self.assertNotIn("action=S", prompt)
        for line in ("- action=U, y=0, collision=no", "- action=U, y=1, collision=yes", "- action=D, y=0, collision=no"):
            self.assertIn(line, prompt)
        self.assertLess(prompt.index("action=U, y=0"), prompt.index("action=U, y=1"))
        self.assertLess(prompt.index("action=U, y=1"), prompt.index("action=D, y=0"))
        with self.assertRaises(ValueError):
            advisor.think(OBS, [{"action": "U", "y": 0, "collision": "no"}])


class EpisodeTests(unittest.TestCase):
    def run_episode(self, directory, **kwargs):
        actor, advisor = agents(**{k: kwargs.pop(k) for k in list(kwargs) if k in {"trace", "actor_hook", "advisor_hook"}})
        return single.run_experiment(seed=0, time_pressure=kwargs.pop("time_pressure", 8),
            log_path=Path(directory)/"episode.json.gz", actor=actor, advisor=advisor,
            metadata=METADATA, **kwargs)

    def test_timeout_reward_gzip_replay_and_all_model_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_episode(folder)
            saved = single.read_json(Path(folder)/"episode.json.gz")
            self.assertEqual(result["y_max"], 3)
            self.assertEqual(result["t"], 100)
            self.assertEqual(result["collisions"], 25)
            self.assertEqual(set(result), {"y_max", "t", "collisions", "status", "episode"})
            self.assertNotIn("reward", saved["summary"])
            self.assertEqual(saved["summary"]["collisions"], 25)
            self.assertEqual(saved["summary"]["y_max"], 3)
            self.assertEqual(saved["summary"]["t"], 100)
            self.assertEqual(saved["summary"]["turns"], 100)
            self.assertEqual(saved["summary"]["final_score"], 0)
            self.assertFalse(saved["summary"]["success"])
            self.assertEqual(batch.completed_reward(result["t"]), 0)
            self.assertEqual(ReplayTrace.verify(saved).report()["verified_steps"], 100)
            self.assertEqual(len(result["episode"]["observer_cycles"]), 1)
            self.assertEqual(saved["steps"][0]["revealed_token_count"], 8)
            self.assertEqual(saved["steps"][1]["revealed_token_count"], 16)
            self.assertNotEqual(saved["steps"][0]["context"], saved["steps"][1]["context"])
            self.assertTrue(all(s["actor_result"]["payload"]["think"] is False for s in saved["steps"]))
            with self.assertRaises(FileExistsError):
                self.run_episode(folder)

    def test_advisor_refresh_after_last_short_chunk_uses_new_state(self):
        def interrupt_after_second(payload):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt()
            return response("", "one two three four five six seven eight nine ten", "length")
        calls = 0
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(KeyboardInterrupt):
                self.run_episode(folder, advisor_hook=interrupt_after_second)
            episode = single.read_json(Path(folder)/"episode.json.gz")
            self.assertEqual([s["revealed_token_count"] for s in episode["steps"]], [8, 10])
            self.assertEqual(episode["summary"]["status"], "interrupted")
            self.assertNotIn("reward", episode["summary"])
            self.assertEqual(set(single.outcome(episode)), {"y_max", "t", "collisions"})
            self.assertEqual(episode["pending_request"]["observation"]["state"]["player_states"], 2)
            self.assertIn('"player_states": 2', episode["pending_request"]["prompt"])
            prompt = episode["pending_request"]["prompt"]
            self.assertIn("Past actions already taken", prompt)
            self.assertIn("Do not infer that an action is good or bad solely because it appears in this history.", prompt)
            for step in episode["steps"]:
                y = step["observation_before"]["state"]["player_states"]
                collision = "yes" if step["collision"] else "no"
                self.assertIn(f"- action={step['action']}, y={y}, collision={collision}", prompt)
                self.assertNotIn("Past actions already taken", step["actor_result"]["prompt"])
            self.assertIn("- none", episode["observer_cycles"][0]["generation"]["prompt"])
            self.assertNotIn("- action=", episode["observer_cycles"][0]["generation"]["prompt"])
            ReplayTrace.verify(episode)

    def test_interrupt_preserves_collision_count_and_does_not_rank_partial(self):
        calls = 0
        def interrupt(payload):
            nonlocal calls
            calls += 1
            if calls == 6:
                raise KeyboardInterrupt()
            return response("U")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(KeyboardInterrupt):
                self.run_episode(folder, actor_hook=interrupt)
            episode = single.read_json(Path(folder)/"episode.json.gz")
            self.assertEqual(episode["summary"]["turns"], 5)
            self.assertEqual(episode["summary"]["t"], 5)
            self.assertEqual(episode["summary"]["collisions"], 1)
            self.assertNotIn("reward", episode["summary"])
            ReplayTrace.verify(episode)

    def test_failed_or_empty_generation_does_not_invent_moves(self):
        for hook in (lambda p: response("", ""), lambda p: (_ for _ in ()).throw(ConnectionError("synthetic offline"))):
            with tempfile.TemporaryDirectory() as folder:
                result = self.run_episode(folder, advisor_hook=hook)
                episode = result["episode"]
                self.assertEqual(result["status"], "failed")
                self.assertEqual(episode["steps"], [])
                self.assertEqual(len(episode["observer_cycles"]), 1)
                self.assertNotIn("reward", episode["summary"])
                self.assertEqual(single.outcome(episode), {"y_max": result["y_max"], "t": result["t"], "collisions": result["collisions"]})
                ReplayTrace.verify(episode)

    def test_actor_network_error_is_not_a_game_of_fallback_stays(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_episode(folder, actor_hook=lambda p: (_ for _ in ()).throw(ConnectionError("synthetic offline")))
            episode = result["episode"]
            self.assertEqual(episode["steps"], [])
            self.assertEqual(len(episode["failed_calls"]), 1)
            self.assertIn("ConnectionError", episode["summary"]["error"])

    def test_goal_counts_y9_despite_empty_terminal_observation(self):
        episode = dict(initial_observation={"state":{"player_states":8}},
            initial_game_score=88, observer_cycles=[], failed_calls=[], steps=[dict(
                turn=13, action="U", observation_before={"state":{"player_states":8}},
                observation_after={}, done=True, collision=False, score=87,
                source="actor", actor_result={})])
        summary = single.summarize(episode)
        self.assertTrue(summary["success"])
        self.assertEqual(summary["y_max"], 9)
        self.assertEqual(summary["t"], 13)
        self.assertEqual(summary["collisions"], 0)
        self.assertNotIn("reward", summary)
        self.assertEqual(batch.completed_reward(summary["t"]), 87)
        failed = single.summarize(episode, error="failure")
        self.assertEqual(failed["status"], "failed")
        self.assertNotIn("reward", failed)
        self.assertEqual(single.outcome({"summary": failed}), {"y_max": 9, "t": 13, "collisions": 0})


class BatchTests(unittest.TestCase):
    def test_30_jobs_same_five_seeds_and_descending_cutoffs(self):
        manifest = batch.new_manifest("qwen3:8b", "qwen3:8b", METADATA)
        self.assertEqual(len(manifest["jobs"]), 30)
        self.assertEqual(tuple(manifest["cutoffs"]), (256, 128, 64, 32, 16, 8))
        for p in manifest["cutoffs"]:
            self.assertEqual([j["seed"] for j in manifest["jobs"] if j["time_pressure"]==p], list(range(5)))
        self.assertNotIn("time_pressure", manifest["config"])

    def test_scheduler_order_and_resume_without_extra_model_calls(self):
        events = []

        def fake(**kwargs):
            events.append((kwargs["time_pressure"], kwargs["seed"], kwargs))
            single.write_json(kwargs["log_path"], dict(real_seed=1000 + kwargs["seed"],
                settings={}, summary=dict(status="completed", turns=10, success=True, y_max=9,
                collisions=0, reward=90, final_score=90, input_tokens=0, output_tokens=0,
                request_latency_seconds=0, fallback_count=0, error=None)))

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            with patch.object(batch, "fetch_metadata", return_value=METADATA), patch.object(batch, "run_experiment", fake), patch.object(batch, "validate_episode"):
                manifest = batch.run_baselines(output)
                self.assertEqual(manifest["status"], "completed")
                self.assertEqual([(pressure, seed) for pressure, seed, _ in events], [(pressure, seed) for pressure in batch.CUTOFFS for seed in batch.SEEDS])
                self.assertTrue(all(kwargs["metadata"] == METADATA for _, _, kwargs in events))
                self.assertTrue(all(isinstance(kwargs["log_path"], Path) for _, _, kwargs in events))
                self.assertTrue(all(
                    kwargs["expected"]["model_digests"] == {role: value["digest"] for role, value in METADATA.items()}
                    for _, _, kwargs in events))
                batch.run_baselines(output, resume=True)
                self.assertEqual(len(events), batch.PLANNED)
                self.assertEqual(len((output / "summary.csv").read_text().splitlines()), batch.PLANNED + 1)
                with patch.object(batch, "fetch_metadata", return_value={k: {**v, "digest": "changed"} for k, v in METADATA.items()}):
                    with self.assertRaisesRegex(ValueError, "digests"):
                        batch.run_baselines(output, resume=True)

    def test_interrupt_preserves_the_partial_log(self):
        def fake(**kwargs):
            single.write_json(kwargs["log_path"], dict(real_seed=1000, summary=dict(
                status="interrupted", final_score=100, reward=None, error="synthetic interrupt")))
            raise KeyboardInterrupt()

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            with patch.object(batch, "fetch_metadata", return_value=METADATA), patch.object(batch, "run_experiment", fake):
                with self.assertRaises(KeyboardInterrupt):
                    batch.run_baselines(output)
            manifest = single.read_json(output / "manifest.json")
            self.assertEqual(manifest["status"], "interrupted")
            self.assertEqual(sum(j["status"] == "pending" for j in manifest["jobs"]), batch.PLANNED - 1)
            started = next(j for j in manifest["jobs"] if j["status"] == "interrupted")
            self.assertIsNone(single.read_json(output / started["log_path"])["summary"]["reward"])

    def test_retry_preserves_failed_attempt_and_checks_frozen_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "run"
            directory.mkdir()
            manifest = batch.new_manifest("qwen3:8b", "qwen3:8b", METADATA)
            # One retained failed attempt, all other cells already handled.
            for job in manifest["jobs"]:
                job["status"] = "failed"
            job = manifest["jobs"][0]
            old = directory / "old.json.gz"
            single.write_json(old, dict(settings={}, real_seed=None, summary=dict(status="failed", final_score=None, error="synthetic error")))
            original = old.read_bytes()
            job.update(log_path=old.name, attempts=[old.name])
            single.write_json(directory / "manifest.json", manifest)

            def fake(**kwargs):
                single.write_json(kwargs["log_path"], dict(settings={}, real_seed=None, summary=dict(status="failed", final_score=None, error="synthetic retry")))

            with patch.object(batch, "fetch_metadata", return_value=METADATA), patch.object(batch, "validate_episode"), patch.object(batch, "run_experiment", fake):
                single.write_json(directory / "manifest.json", manifest)
                updated = batch.run_baselines(directory, resume=True, retry_failed=True)
            self.assertEqual(old.read_bytes(), original)
            self.assertEqual(len(updated["jobs"][0]["attempts"]), 2)
            self.assertIn("attempt2", updated["jobs"][0]["log_path"])

    def test_resume_rejects_implementation_hash_mismatch_before_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            manifest_path = directory / "manifest.json"
            manifest = batch.new_manifest("qwen3:8b", "qwen3:8b", METADATA)
            manifest["implementation_sha256"]["actor.py"] = "0" * 64
            single.write_json(manifest_path, manifest)
            original = manifest_path.read_bytes()

            with (
                patch.object(batch, "fetch_metadata", return_value=METADATA),
                patch.object(batch, "run_experiment") as run,
                self.assertRaisesRegex(ValueError, "changed implementation"),
            ):
                batch.run_baselines(directory, resume=True)

            run.assert_not_called()
            self.assertEqual(manifest_path.read_bytes(), original)

    def test_missing_grid_cells_and_missing_completed_logs_are_not_success(self):
        manifest = batch.new_manifest("qwen3:8b", "qwen3:8b", METADATA)
        broken = copy.deepcopy(manifest)
        broken["jobs"].pop()
        with self.assertRaisesRegex(ValueError, "30"):
            batch.validate_grid(broken)
        calls = []

        def fail_if_called(**kwargs):
            calls.append(kwargs)
            raise AssertionError("No implicit retry")

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "run"
            directory.mkdir()
            for job in manifest["jobs"]:
                job["status"] = "completed"
            single.write_json(directory / "manifest.json", manifest)
            with patch.object(batch, "fetch_metadata", return_value=METADATA), patch.object(batch, "run_experiment", fail_if_called):
                updated = batch.run_baselines(directory, resume=True)
            self.assertEqual(calls, [])
            self.assertEqual(updated["status"], "incomplete")
            self.assertTrue(all(j["status"] == "failed" for j in updated["jobs"]))

    def test_plots_replay_real_log_and_keep_missing_cells_as_gaps(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder)/"run";directory.mkdir()
            actor,advisor=agents()
            path=directory/"trajectory.json.gz"
            result=single.run_experiment(seed=0,time_pressure=8,log_path=path,
                actor=actor,advisor=advisor,metadata=METADATA)
            episode=result["episode"]
            manifest=batch.new_manifest("qwen3:8b","qwen3:8b",METADATA)
            job=next(j for j in manifest["jobs"] if j["seed"]==0 and j["time_pressure"]==8)
            job.update(status="completed",log_path=path.name,attempts=[path.name])
            single.write_json(directory/"manifest.json",manifest)
            with patch("decision_model_experiments.models.post_json",side_effect=AssertionError("No model calls while plotting")):
                paths=create_plots(directory,Path(folder)/"figures")
            self.assertEqual({p.suffix for p in paths},{".png",".svg"})
            self.assertTrue(all(p.stat().st_size>1000 for p in paths))
            data=single.read_json(Path(folder)/"figures"/"plot_data.json")
            self.assertEqual(data["completed"],1)
            self.assertEqual(data["planned"],30)
            self.assertEqual(data["completed_by_cutoff"]["8"],1)
            completed_row=next(row for row in data["rows"] if row["status"]=="completed")
            summary=result["episode"]["summary"]
            self.assertEqual(completed_row["t"], summary["t"])
            self.assertEqual(completed_row["turns"], summary["turns"])
            self.assertEqual(completed_row["y_max"], summary["y_max"])
            self.assertEqual(completed_row["collisions"], summary["collisions"])
            self.assertEqual(completed_row["final_score"], summary["final_score"])
            self.assertEqual(completed_row["native_game_score"], summary["final_score"])
            self.assertEqual(completed_row["reward"], batch.completed_reward(summary["t"]))
            self.assertEqual(result["y_max"], completed_row["y_max"])
            self.assertEqual(result["t"], completed_row["t"])
            self.assertEqual(result["collisions"], completed_row["collisions"])
            sweep = data["formula_sweep"]
            self.assertEqual(sweep["expression"], FORMULA)
            self.assertEqual(len(sweep["episodes"]), 1)
            scored = sweep["episodes"][0]
            self.assertEqual((scored["t"], scored["y_max"], scored["collisions"]),
                             (completed_row["t"], completed_row["y_max"], completed_row["collisions"]))
            self.assertEqual(len(scored["scores"]), len(weight_grid()))
            by_weights = {(s["gamma"], s["alpha"], s["beta"]): s for s in scored["scores"]}
            self.assertEqual(set(by_weights), set(weight_grid()))
            for gamma, alpha, beta in weight_grid():
                expected = formula_value(scored["t"], scored["y_max"], scored["collisions"], gamma, alpha, beta)
                self.assertEqual(by_weights[(gamma, alpha, beta)]["value"], expected)
            self.assertEqual(by_weights[BASELINE_WEIGHTS]["value"], completed_row["reward"])
            self.assertEqual(
                by_weights[PROMPT_WEIGHTS]["value"],
                3 * (100 - scored["t"]) + scored["y_max"] - 2 * scored["collisions"],
            )
            self.assertEqual({p.name for p in paths}, {
                "baseline_metrics.png", "baseline_metrics.svg",
                "reward_formula_sweep.png", "reward_formula_sweep.svg",
            })
            corrupt=copy.deepcopy(episode);corrupt["summary"]["y_max"]=999
            single.write_json(path,corrupt)
            with self.assertRaisesRegex(ValueError,"y_max"):
                create_plots(directory,Path(folder)/"bad")


if __name__ == "__main__":
    unittest.main()
