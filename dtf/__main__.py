# CLI for the diagnosis and repair study. Separates train smoke, validation
# repair selection, and evaluation of frozen setups on the test split.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Run cached DTF stages from the repository root with python -m dtf --help.
Inputs: endpoints, a run directory, and optional frozen manifests. Outputs: logs and scores.
"""
import argparse
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from age_study import common
from age_study.worksheet.config import THINKING_BUDGET
from age_study.worksheet.summary import summarize as worksheet_summary

from .boards import SNAPSHOTS, get_boards
from .clients import DEFAULT_PLAYER, MODEL, PLAYER_MODES, QwenClient, request_chat
from .dry_run import DEFAULT_FIXERS, FIXERS, smoke_plan, suite_plan
from .fixers import AllFixes, BlindFixer, DiagnosisFixer, NoFixer, RandomFixer
from .fixes import Setup
from .loop import measure, run_loop, summarize, write_record
from .report import STAGES, load_thresholds
from .runtime import RunRuntime


def client(args, runtime, boards=(), variant=DEFAULT_PLAYER):
    if getattr(args, "fake", False):
        from .tests.fake import FakeModel
        return FakeModel(boards)
    if not args.model_url:
        raise ValueError("--model-url is required for live calls")
    return QwenClient(args.model_url, os.environ.get(args.model_key_env, "EMPTY"), seed=7,
                      variant=variant, runtime=runtime, workers=args.workers)


def usage(model):
    return {key: getattr(model, key) for key in ("calls", "prompt_tokens", "completion_tokens")
            if hasattr(model, key)}


def experiment_config():
    return dict(model=MODEL, model_seed=7, rates=list(common.RATES), ages=list(common.AGES),
                thresholds=load_thresholds(), thinking_budget=THINKING_BUDGET,
                snapshot_sha256=sha256(SNAPSHOTS.read_bytes()).hexdigest())


def build_fixer(name, args, cache):
    if name in ("diagnosis", "blind"):
        if not args.fixer_url or not args.fixer_model:
            raise ValueError("API fixers require --fixer-url and --fixer-model")
        factory = DiagnosisFixer if name == "diagnosis" else BlindFixer

        def transport(url, key, payload):
            response, _ = cache.remember("/fixer/chat/completions", payload,
                                         lambda: request_chat(url, key, payload))
            return response

        return factory(args.fixer_url, args.fixer_model, args.fixer_key_env, transport)
    return {"random": lambda: RandomFixer(args.random_seed), "none": NoFixer, "all": AllFixes}[name]()


def run_smoke(args, runtime, out):
    boards = get_boards("train")[:5]
    model = client(args, runtime, boards, args.player_mode)
    with out.open("x") as stream:
        try:
            scores, rows, _ = measure(boards, model, Setup(), stages=args.probe)
            summary = worksheet_summary(dict(parsed["generation"], parse=parsed)
                                        for _, parsed, *_rest in rows) if rows else None
            if summary is not None:
                print(json.dumps(summary, sort_keys=True))
            write_record(stream, dict(split="train", player_mode=args.player_mode,
                                      ids=[board["id"] for board in boards], worksheet_summary=summary,
                                      scores=summarize(scores), usage=usage(model)))
        except Exception as exc:
            write_record(stream, dict(status="error", error=str(exc), usage=usage(model)))
            raise


def run_fixers(args, names, runtime, run_dir):
    fixers = [build_fixer(name, args, runtime.cache) for name in names]
    model = client(args, runtime, variant=args.player_mode)
    for name, fixer in zip(names, fixers):
        out = args.out or run_dir / f"{name}.jsonl"
        frozen = args.frozen or run_dir / f"{name}.frozen.json"
        previous = usage(model)
        with frozen.open("x") as stream:
            result = run_loop(fixer, model, args.max_rounds, log_path=out)
            write_record(stream, dict(experiment_config(), setup=result["setup"], selection_split="val",
                                      fixer=name, random_seed=args.random_seed, player_mode=args.player_mode,
                                      validation_log=str(out),
                                      usage={key: value - previous[key] for key, value in usage(model).items()}))


def run_final(args, runtime, out):
    setups = {}
    modes = set()
    config = experiment_config()
    for path in args.frozen:
        manifest = json.loads(path.read_text())
        if manifest["selection_split"] != "val" or any(manifest.get(k) != v for k, v in config.items()):
            raise ValueError(f"Incompatible frozen manifest: {path}")
        setup = Setup(**manifest["setup"])
        modes.add(manifest["player_mode"])
        # Different fixers can select the same setup. Evaluate it once and keep
        # all source manifests in the test record.
        setups.setdefault(setup, []).append(str(path))
    if len(modes) != 1 or not modes <= set(PLAYER_MODES):
        raise ValueError("Final evaluation requires one shared frozen player mode")
    player = modes.pop()
    model = client(args, runtime, variant=player)
    with out.open("x") as stream:
        boards = get_boards("test")
        for setup, sources in setups.items():
            record = dict(split="test", setup=asdict(setup), player_mode=player, manifests=sources,
                          ids=[board["id"] for board in boards])
            try:
                scores, _, _ = measure(boards, model, setup)
                write_record(stream, dict(record, scores=summarize(scores), cumulative_usage=usage(model)))
            except Exception as exc:
                write_record(stream, dict(record, status="error", error=str(exc), cumulative_usage=usage(model)))
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--fake", action="store_true")
    smoke.add_argument("--probe", choices=STAGES, action="append")
    loop = commands.add_parser("loop")
    fixers = loop.add_mutually_exclusive_group()
    fixers.add_argument("--fixers", nargs="+", choices=FIXERS)
    fixers.add_argument("--fixer", choices=FIXERS, help=argparse.SUPPRESS)
    loop.add_argument("--fixer-url")
    loop.add_argument("--fixer-model")
    loop.add_argument("--fixer-key-env", default="FIXER_API_KEY")
    loop.add_argument("--random-seed", type=int, default=473)
    loop.add_argument("--max-rounds", type=int, choices=range(1, 4), default=3)
    loop.add_argument("--frozen", type=Path)
    final = commands.add_parser("final")
    final.add_argument("--frozen", required=True, type=Path, nargs="+")
    for command in (smoke, loop):
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--player-mode", choices=PLAYER_MODES, default=DEFAULT_PLAYER)
    for command in (smoke, loop, final):
        command.add_argument("--model-url")
        command.add_argument("--model-key-env", default="DTF_MODEL_API_KEY")
        command.add_argument("--out", type=Path)
        command.add_argument("--run-dir", type=Path)
        command.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    names = tuple(dict.fromkeys(args.fixers or ([args.fixer] if args.fixer else DEFAULT_FIXERS))) if (
        args.command == "loop") else ()
    run_dir = args.run_dir or (args.out.parent if args.out else None)

    if getattr(args, "dry_run", False):
        if args.command == "smoke":
            smoke_plan(get_boards("train")[:5], args.probe or STAGES, args.player_mode, run_dir)
        else:
            suite_plan(args.max_rounds, names, args.player_mode, run_dir)
        return
    if not run_dir:
        parser.error("execution requires --run-dir or --out")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "loop" and len(names) != 1 and (args.out or args.frozen):
        parser.error("use --run-dir for multiple fixers")
    runtime = RunRuntime(run_dir, args.command)
    if args.command == "smoke":
        run_smoke(args, runtime, args.out or run_dir / "train-smoke.jsonl")
    elif args.command == "loop":
        run_fixers(args, names, runtime, run_dir)
    else:
        run_final(args, runtime, args.out or run_dir / "final-test.jsonl")


if __name__ == "__main__":
    main()
