"""Offline tests using synthetic model responses and real simulator replay.

Run: python -m unittest train_efficient_reasoning.tests.test_baselines -v
Inputs: temporary files, real development maps, fake HTTP and child processes.
Outputs: assertions only; no saved tests are represented as research results.
Covers actor/advisor APIs, frozen prompts, reveal freshness, outcome components,
failures, gzip replay, the 45-job grid, resume and the strict two-worker cap.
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
from train_efficient_reasoning.create_plots import create_plots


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
        self.assertNotIn("tokens at a time", advisor.last_prompt)
        self.assertEqual(advisor.last_result.done_reason, "length")
        self.assertEqual(len(ADVISOR_HASH), 64)
        self.assertEqual(ADVISOR_HASH, "335d479b24e09d9d4cceea9f66ddecd6241cdb0b65aa6cb93bc3ec91d02a25d1")
        with self.assertRaises(TypeError):
            Advisor(prompt="override")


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
    def test_45_jobs_same_five_seeds_and_descending_cutoffs(self):
        manifest = batch.new_manifest("qwen3:8b", "qwen3:8b", METADATA)
        self.assertEqual(len(manifest["jobs"]), 45)
        self.assertEqual(tuple(manifest["cutoffs"]), (2048,1024,512,256,128,64,32,16,8))
        for p in manifest["cutoffs"]:
            self.assertEqual([j["seed"] for j in manifest["jobs"] if j["time_pressure"]==p], list(range(5)))
        self.assertNotIn("time_pressure", manifest["config"])
        with self.assertRaises(ValueError):
            batch.run_baselines("unused", workers=3)

    def test_scheduler_cap_order_and_resume_without_extra_model_calls(self):
        events=[]; live=set(); peak=0
        class Child:
            def __init__(self, command, **kwargs):
                nonlocal peak
                self.seed=int(command[command.index("--seed")+1]);self.pressure=int(command[command.index("--time-pressure")+1])
                self.path=Path(command[command.index("--log-path")+1]);self.returncode=None
                self.polls=0;live.add(id(self));peak=max(peak,len(live));events.append((self.pressure,self.seed))
            def poll(self):
                if self.returncode is None:
                    self.polls+=1
                    if self.polls < 2:return None
                    self.returncode=0;live.remove(id(self))
                    single.write_json(self.path, dict(real_seed=1000+self.seed,
                        settings={}, summary=dict(status="completed",turns=10,success=True,y_max=9,
                        collisions=0,reward=90,final_score=90,input_tokens=0,output_tokens=0,
                        request_latency_seconds=0,fallback_count=0,error=None)))
                return self.returncode
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/"run"
            with patch.object(batch,"fetch_metadata",return_value=METADATA), patch.object(batch.subprocess,"Popen",Child), patch.object(batch,"validate_episode"):
                manifest=batch.run_baselines(output,workers=2,poll_seconds=0)
                self.assertEqual(manifest["status"],"completed")
                self.assertEqual(peak,2)
                self.assertEqual(len(events),45)
                self.assertEqual(events,[(p,s) for p in batch.CUTOFFS for s in batch.SEEDS])
                batch.run_baselines(output,workers=2,resume=True,poll_seconds=0)
                self.assertEqual(len(events),45)
                self.assertEqual(len((output/"summary.csv").read_text().splitlines()),46)
                with patch.object(batch,"fetch_metadata",return_value={k:{**v,"digest":"changed"} for k,v in METADATA.items()}):
                    with self.assertRaisesRegex(ValueError,"digests"):
                        batch.run_baselines(output,resume=True)

    def test_interrupt_signals_both_children_and_preserves_their_logs(self):
        children=[]
        class Child:
            def __init__(self, command, **kwargs):
                self.path=Path(command[command.index("--log-path")+1])
                self.returncode=None;self.signals=[];children.append(self)
            def poll(self):return self.returncode
            def send_signal(self, sig):
                self.signals.append(sig);self.returncode=-sig
                single.write_json(self.path,dict(real_seed=1000,summary=dict(
                    status="interrupted",final_score=100,reward=None,error="synthetic interrupt")))
            def wait(self,timeout=None):return self.returncode
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/"run"
            with patch.object(batch,"fetch_metadata",return_value=METADATA), patch.object(batch.subprocess,"Popen",Child), patch.object(batch.time,"sleep",side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    batch.run_baselines(output,workers=2)
            self.assertEqual(len(children),2)
            self.assertTrue(all(c.signals==[batch.signal.SIGINT] for c in children))
            manifest=single.read_json(output/"manifest.json")
            self.assertEqual(manifest["status"],"interrupted")
            self.assertEqual(sum(j["status"]=="pending" for j in manifest["jobs"]),43)
            self.assertTrue(all(single.read_json(c.path)["summary"]["reward"] is None for c in children))

    def test_retry_preserves_failed_attempt_and_checks_frozen_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder)/"run";directory.mkdir()
            manifest=batch.new_manifest("qwen3:8b","qwen3:8b",METADATA)
            # One retained failed attempt, all other cells already handled.
            for job in manifest["jobs"]:job["status"]="failed"
            job=manifest["jobs"][0];old=directory/"old.json.gz"
            single.write_json(old,dict(settings={},real_seed=None,summary=dict(status="failed",final_score=None,error="synthetic error")))
            original=old.read_bytes();job.update(log_path=old.name,attempts=[old.name])
            single.write_json(directory/"manifest.json",manifest)
            class Child:
                def __init__(self,command,**kwargs):
                    self.path=Path(command[command.index("--log-path")+1]);self.returncode=1
                    single.write_json(self.path,dict(settings={},real_seed=None,summary=dict(status="failed",final_score=None,error="synthetic retry")))
                def poll(self):return self.returncode
            with patch.object(batch,"fetch_metadata",return_value=METADATA),patch.object(batch,"validate_episode"),patch.object(batch.subprocess,"Popen",Child):
                single.write_json(directory/"manifest.json",manifest)
                updated=batch.run_baselines(directory,resume=True,retry_failed=True,poll_seconds=0)
            self.assertEqual(old.read_bytes(),original)
            self.assertEqual(len(updated["jobs"][0]["attempts"]),2)
            self.assertIn("attempt2",updated["jobs"][0]["log_path"])

    def test_missing_grid_cells_and_missing_completed_logs_are_not_success(self):
        manifest=batch.new_manifest("qwen3:8b","qwen3:8b",METADATA)
        broken=copy.deepcopy(manifest);broken["jobs"].pop()
        with self.assertRaisesRegex(ValueError,"45"):
            batch.validate_grid(broken)
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder)/"run";directory.mkdir()
            for job in manifest["jobs"]:job["status"]="completed"
            single.write_json(directory/"manifest.json",manifest)
            with patch.object(batch,"fetch_metadata",return_value=METADATA),patch.object(batch.subprocess,"Popen",side_effect=AssertionError("No implicit retry")):
                updated=batch.run_baselines(directory,resume=True)
            self.assertEqual(updated["status"],"incomplete")
            self.assertTrue(all(j["status"]=="failed" for j in updated["jobs"]))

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
            self.assertEqual(data["planned"],45)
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
            corrupt=copy.deepcopy(episode);corrupt["summary"]["y_max"]=999
            single.write_json(path,corrupt)
            with self.assertRaisesRegex(ValueError,"y_max"):
                create_plots(directory,Path(folder)/"bad")


if __name__ == "__main__":
    unittest.main()
