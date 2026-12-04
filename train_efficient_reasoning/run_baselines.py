"""Run the 6-cutoff x 5-map baseline grid, one episode at a time.

CLI: python -m train_efficient_reasoning.run_baselines --output-dir NEW_DIR
     --reasoner-model qwen3:4b --actor-model qwen3:4b
Inputs: installed models and output folder. Outputs: frozen manifest, summary.csv,
30 clearly named replay-compatible .json.gz trajectories, and per-job stdout.
Each episode is run_experiment in this process. --resume continues missing jobs;
--retry-failed adds new attempts, preserving old records. Tests:
tests/test_baselines.py. Hypothesis, compute allowance and checks are documented
in README.md. This module never supplies environment actions.
"""

import argparse
import csv
import hashlib
import inspect
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from decision_model_experiments.replay import ReplayTrace
from train_efficient_reasoning.actor import DEFAULT_MODEL
from train_efficient_reasoning.run_single_experiment import (
    fetch_metadata, now, outcome, read_json, run_experiment, settings, source_hashes, summarize, write_json,
)


CUTOFFS = (8, 16, 32, 64, 128, 256)
SEEDS = (0, 1, 2, 3, 4)
PLANNED = len(CUTOFFS) * len(SEEDS)
FIELDS = ("seed", "actual_seed", "time_pressure", "status", "t", "turns", "success",
          "y_max", "collisions", "reward", "final_score", "native_game_score",
          "input_tokens", "output_tokens", "request_latency_seconds", "fallback_count",
          "log_path", "error")


def fixed_config(reasoner_model, actor_model):
    config = settings(0, 8, reasoner_model, actor_model)
    return {k: v for k, v in config.items() if k not in {"seed", "time_pressure"}}


def validate_grid(manifest):
    expected = [(p, s) for p in CUTOFFS for s in SEEDS]
    actual = [(j["time_pressure"], j["seed"]) for j in manifest["jobs"]]
    if manifest["cutoffs"] != list(CUTOFFS) or manifest["seeds"] != list(SEEDS) or actual != expected:
        raise ValueError(f"Manifest must contain all {PLANNED} unique cells in the frozen order")


def new_manifest(reasoner_model, actor_model, metadata):
    from realtimegym.environments import freeway
    source = Path(inspect.getfile(freeway))
    return dict(
        schema_version=1, created_at=now(), status="running",
        hypothesis="Larger revealed reasoning prefixes reduce early collisions and improve crossing reward; plateau is possible once a full trace fits.",
        config=fixed_config(reasoner_model, actor_model),
        model_digests={role: m["digest"] for role, m in metadata.items()},
        model_metadata=metadata, cutoffs=list(CUTOFFS), seeds=list(SEEDS),
        implementation_sha256=source_hashes(),
        compute_allowance=f"{PLANNED} planned local episodes; at most 100 turns each, one episode at a time. No paid APIs or model downloads. Explicit retry adds a preserved attempt.",
        stop_condition=f"Stop after all {PLANNED} jobs have recorded outcomes, or on interruption. Failed/missing outcomes are never reported as successful.",
        reward="runner records y_max, t, collisions and does not score them; baseline callers use 100-t on completed episodes; timeout t=100",
        python=sys.version, simulator_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        assistance="Implementation and verification assisted by OpenAI Codex; human review required.",
        jobs=[dict(seed=s, time_pressure=p, status="pending", attempts=[], log_path=None)
              for p in CUTOFFS for s in SEEDS],
    )


def validate_episode(episode, job, manifest):
    """Reject mixed settings, model drift, damaged replay or incorrect metrics."""
    expected = {**manifest["config"], "seed": job["seed"], "time_pressure": job["time_pressure"]}
    if any(episode["settings"].get(k) != v for k, v in expected.items()):
        raise ValueError("Episode configuration differs from frozen manifest")
    if episode["settings"].get("model_digests") != manifest["model_digests"]:
        raise ValueError("Episode model digests differ from frozen manifest")
    ReplayTrace.verify(episode)
    if episode["summary"]["status"] == "completed":
        derived = summarize(episode)
        for key in ("turns", "t", "y_max", "collisions", "success"):
            if episode["summary"].get(key) != derived[key]:
                raise ValueError(f"Incorrect saved metric: {key}")


def completed_reward(t):
    """Score one finished episode by turns remaining."""
    return 100 - t


def summary_rows(directory, manifest):
    rows = []
    for job in manifest["jobs"]:
        row = {k: None for k in FIELDS}
        row.update(seed=job["seed"], time_pressure=job["time_pressure"],
                   status=job["status"], log_path=job["log_path"], error=job.get("error"))
        if job["log_path"] and (directory / job["log_path"]).exists():
            try:
                episode = read_json(directory / job["log_path"])
                summary = episode["summary"]
                if "t" in summary and "turns" in summary and summary["t"] != summary["turns"]:
                    raise ValueError("Saved t and turns differ")
                components = outcome(episode)
                row.update({k: summary.get(k) for k in FIELDS if k in summary and k != "reward"})
                row.update(actual_seed=episode["real_seed"],
                           t=components["t"], turns=components["t"],
                           y_max=components["y_max"], collisions=components["collisions"],
                           final_score=summary["final_score"], native_game_score=summary["final_score"])
                # Score only a verified completed episode. Partials stay blank.
                if job["status"] == "completed" and None not in components.values():
                    row["reward"] = completed_reward(components["t"])
                else:
                    row.update(status=job["status"], reward=None, error=job.get("error") or summary.get("error"))
            except (OSError, ValueError, KeyError, TypeError) as exception:
                row.update(status="failed", reward=None, error=str(exception))
        rows.append(row)
    return rows


def checkpoint(directory, manifest):
    manifest["updated_at"] = now()
    write_json(directory / "manifest.json", manifest)
    path = directory / "summary.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows(directory, manifest))
    temporary.replace(path)


def _write_summary(result):
    """Append the saved summary to the episode's stdout log."""
    if not isinstance(result, dict):
        return
    summary = (result.get("episode") or {}).get("summary")
    if summary is None:
        return
    try:
        print(json.dumps(summary, indent=2), flush=True)
    except (TypeError, ValueError):
        return


def _record_outcome(directory, job, manifest, execution_error=None):
    """Read the saved trajectory and store its status on the job."""
    try:
        episode = read_json(directory / job["log_path"])
        validate_episode(episode, job, manifest)
        job["status"] = episode["summary"]["status"]
        job["error"] = episode["summary"].get("error")
        if execution_error is not None and job["status"] == "completed":
            job.update(status="failed", error=f"{type(execution_error).__name__}: {execution_error}")
    except (OSError, ValueError, KeyError, TypeError) as exception:
        if execution_error is not None:
            job.update(status="failed", error=f"{type(execution_error).__name__}: {execution_error}")
        else:
            job.update(status="failed", error=f"{type(exception).__name__}: {exception}")


def run_baselines(output_dir, *, reasoner_model=DEFAULT_MODEL, actor_model=DEFAULT_MODEL,
                  resume=False, retry_failed=False):
    if retry_failed and not resume:
        raise ValueError("--retry-failed requires --resume")
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=resume)
    metadata = fetch_metadata(reasoner_model, actor_model)
    manifest_path = directory / "manifest.json"
    manifest = read_json(manifest_path) if resume and manifest_path.exists() else new_manifest(reasoner_model, actor_model, metadata)
    if manifest["config"] != fixed_config(reasoner_model, actor_model):
        raise ValueError("Cannot resume with changed models, settings or prompts")
    if manifest["implementation_sha256"] != source_hashes():
        raise ValueError("Cannot resume with changed implementation")
    if manifest["model_digests"] != {k: v["digest"] for k, v in metadata.items()}:
        raise ValueError("Cannot resume with changed model digests")
    validate_grid(manifest)
    for job in manifest["jobs"]:
        if job["log_path"]:
            try:
                episode = read_json(directory / job["log_path"])
                validate_episode(episode, job, manifest)
                job["status"] = episode["summary"]["status"]
                job["error"] = episode["summary"].get("error")
            except (OSError, ValueError, KeyError, TypeError) as exception:
                job.update(status="failed", error=str(exception))
            if job["status"] == "running":
                job.update(status="interrupted", error="Prior coordinator stopped before this episode completed")
        elif job["status"] == "completed":
            job.update(status="failed", error="Completed job has no trajectory log")
        if retry_failed and job["status"] != "completed":
            job["status"] = "pending"
    manifest.update(status="running", resumed_at=now() if resume else None)
    checkpoint(directory, manifest)
    expected = {
        "implementation_sha256": manifest["implementation_sha256"],
        "config": manifest["config"],
        "model_digests": manifest["model_digests"],
    }
    current = None
    try:
        # Finish all five matched maps before starting the next smaller cutoff.
        for pressure in CUTOFFS:
            pending = [j for j in manifest["jobs"] if j["time_pressure"] == pressure and j["status"] == "pending"]
            for job in pending:
                attempt = len(job["attempts"]) + 1
                suffix = "" if attempt == 1 else f"_attempt{attempt}"
                name = f"seed_{job['seed']}_tp_{pressure}{suffix}"
                relative = f"trajectories/{name}.json.gz"
                (directory / "trajectories").mkdir(exist_ok=True)
                stdout_path = directory / "trajectories" / f"{name}.stdout.txt"
                try:
                    stdout = stdout_path.open("x", encoding="utf-8")
                except OSError as exception:
                    job.update(status="failed", error=f"Episode launch failed: {exception}")
                    checkpoint(directory, manifest)
                    continue
                job.update(status="running", log_path=relative, error=None)
                job["attempts"].append(relative)
                current = job
                checkpoint(directory, manifest)
                print(f"Started seed={job['seed']} time_pressure={pressure}", flush=True)
                execution_error = None
                with stdout:
                    with redirect_stdout(stdout), redirect_stderr(stdout):
                        try:
                            result = run_experiment(
                                seed=job["seed"], time_pressure=pressure,
                                log_path=directory / relative, reasoner_model=reasoner_model,
                                actor_model=actor_model, metadata=metadata, expected=expected,
                            )
                        except Exception as exception:
                            execution_error = exception
                        else:
                            _write_summary(result)
                _record_outcome(directory, job, manifest, execution_error)
                current = None
                checkpoint(directory, manifest)
                print(f"Finished seed={job['seed']} time_pressure={pressure} status={job['status']}", flush=True)
    except BaseException:
        # run_experiment saves the partial trace before this interrupt propagates.
        manifest["status"] = "interrupted"
        if current is not None and current["status"] == "running":
            current.update(status="interrupted", error="Coordinator interrupted; partial log preserved")
        raise
    finally:
        if manifest["status"] != "interrupted":
            manifest["status"] = "completed" if all(j["status"] == "completed" for j in manifest["jobs"]) else "incomplete"
        checkpoint(directory, manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reasoner-model", default=DEFAULT_MODEL)
    parser.add_argument("--actor-model", default=DEFAULT_MODEL)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    manifest = run_baselines(**vars(args))
    return 0 if manifest["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
