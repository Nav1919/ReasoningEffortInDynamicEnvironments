# Compare repairs on validation boards and save each proposal and decision.
# The frozen output records the retained setup for a separate test evaluation.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Run the validation repair loop. Import run_loop(fixer, model_client, max_rounds=3).
Inputs: fixer, model client, and optional new log path. Outputs: frozen setup and JSONL.
"""
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from age_study import common

from .boards import get_boards
from .bootstrap import paired_interval
from .fixers import AllFixes, BlindFixer, NoFixer
from .fixes import MENU, Setup, apply_fix, worked_example
from .probes import decide, forecast, reading, timing
from .report import load_thresholds, make_report


def write_record(stream, record):
    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()


def measure(boards, model_client, setup, env_factory=common.make_env, stages=None):
    example = worked_example(setup)
    reading_example = example if setup.targeted_example in reading.KINDS else None
    worksheet_example = example if reading_example is None else None
    stages = set(stages or ("reading", "forecast", "decide", "timing"))
    results = {}
    if "reading" in stages:
        results["reading"] = reading.run(boards, model_client, setup, reading_example)
    rows = list(forecast.collect(boards, model_client, setup, worksheet_example)) if stages - {"reading"} else []
    quick = list(forecast.collect(boards, model_client, setup, worksheet_example, thinking=False)) if (
        setup.thinking_mode is not None and "timing" in stages) else []
    if "forecast" in stages:
        results["forecast"] = forecast.score(rows)
    if "decide" in stages:
        results["decide"] = decide.score(rows, setup, env_factory)
    if "timing" in stages:
        results["timing"] = timing.score(rows, setup, quick, env_factory=env_factory)
    results["usage"] = dict(calls=results.get("reading", {}).get("calls", 0) + sum(
                                row[1]["generation"]["calls"] for row in rows + quick),
                            completion_tokens=results.get("reading", {}).get("completion_tokens", 0)
                            + sum(row[-1] for row in rows + quick),
                            uncached_tokens=results.get("reading", {}).get("uncached_tokens", 0)
                            + sum(row[1]["generation"].get("uncached_tokens", row[-1]) for row in rows + quick))
    return results, rows, quick


def summarize(results):
    return {name: {key: value for key, value in scores.items() if key not in ("examples", "board_scores")}
            for name, scores in results.items()}


def enough(value, limit):
    return value >= limit or math.isclose(value, limit, rel_tol=0, abs_tol=1e-12)


def run_loop(fixer, model_client, max_rounds=3, *, log_path=None, env_factory=common.make_env):
    if max_rounds < 1:
        raise ValueError("max_rounds must be positive")
    if log_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        log_path = Path(f"dtf-loop-{stamp}.jsonl")
    log_path = Path(log_path)
    boards = get_boards("val")
    thresholds = load_thresholds()
    setup, history, tried = Setup(), [], set()
    with log_path.open("x") as stream:
        for number in range(1, max_rounds + 1):
            record = dict(round=number, kept=False)
            try:
                before, base_rows, base_quick = measure(boards, model_client, setup, env_factory)
                diagnosis = make_report(before, thresholds)
                stage = diagnosis["first_failing_stage"]
                record.update(diagnosis=diagnosis, before=summarize(before), after=None,
                              fix=None, hypothesis=None, prediction=None, paired_bootstrap_ci=None)
                menu = {name: description for name, description in MENU.items() if name not in tried}
                if stage is None or not menu:
                    record["status"] = "thresholds_passed" if stage is None else "menu_exhausted"
                else:
                    visible = {"overall_score": diagnosis["overall_score"]} if isinstance(fixer, BlindFixer) else diagnosis
                    try:
                        choice = fixer.choose(json.loads(json.dumps(visible)), dict(menu),
                                              [{"fix": entry["fix"]} for entry in history])
                    finally:
                        record["fixer_exchange"] = getattr(fixer, "exchange", None)
                    choice = choice if isinstance(choice, dict) else {}
                    fix = choice.get("fix")
                    record.update(fix=fix, hypothesis=choice.get("hypothesis"),
                                  prediction=choice.get("expected_change"), proposal=choice)
                    bundle = fix if isinstance(fixer, AllFixes) and fix == list(menu) else [fix]
                    valid = all(isinstance(name, str) and name in menu for name in bundle)
                    valid &= all(isinstance(choice.get(field), str) and bool(choice[field].strip())
                                 for field in ("hypothesis", "expected_change"))
                    if isinstance(fixer, NoFixer) and fix is None:
                        record["status"] = "control"
                    elif not valid:
                        record["status"] = "invalid"
                    else:
                        tried.update(bundle)
                        candidate = setup
                        for name in bundle:
                            candidate = apply_fix(candidate, name, diagnosis["weakest_category"])
                        after, new_rows, new_quick = measure(boards, model_client, candidate, env_factory)
                        # Score both setups against horizons that include the other
                        # setup's token use, so a repair cannot win by moving the cutoff.
                        before["timing"] = timing.score(
                            base_rows, setup, base_quick, new_rows + new_quick, env_factory)
                        after["timing"] = timing.score(
                            new_rows, candidate, new_quick, base_rows + base_quick, env_factory)
                        old, new = before[stage]["score"], after[stage]["score"]
                        delta = new - old if new is not None and old is not None else None
                        lanes = after["timing"]["mean_lanes"] - before["timing"]["mean_lanes"]
                        ci = paired_interval(before[stage]["board_scores"], after[stage]["board_scores"])
                        kept = (delta is not None and enough(delta, 0.05) and enough(lanes, -0.05)
                                and ci is not None and ci["lower"] > 0)
                        if kept:
                            setup = candidate
                        record.update(before=summarize(before), after=summarize(after),
                                      stage_change=delta, lanes_change=lanes, paired_bootstrap_ci=ci, kept=kept,
                                      candidate_setup=asdict(candidate), status="kept" if kept else "reverted")
            except Exception as exc:
                record.update(status="error", error=f"{type(exc).__name__}: {exc}")
                write_record(stream, record)
                raise
            write_record(stream, record)
            history.append(record)
            if not record["kept"]:
                break
    return dict(setup=asdict(setup), rounds=history, log_path=str(log_path))
