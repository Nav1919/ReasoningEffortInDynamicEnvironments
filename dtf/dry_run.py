# Plan DTF work without inference. The estimate checks existing cache entries
# and reports projected calls and tokens, which can differ from measured usage.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Tests: dtf/tests/test_runtime.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Added regression coverage: dtf/tests/test_contracts.py
#   (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/74).
# Remaining coverage: A complete cross-stage exact budget fixture remains untested.

"""Estimate cache misses and generated tokens. Run python -m dtf loop --dry-run.
Inputs: snapshots, player mode, fixers and optional run cache. Outputs: no-call estimates.
"""
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

from age_study.collect_calls import WORKSHEET_VARIANTS, load_jsonl, worksheet_job, worksheet_payload
from age_study.worksheet.config import THINKING_BUDGET

from .boards import SNAPSHOTS, get_boards
from .clients import READING_BUDGET, reading_payload
from .fixes import Setup, worked_example
from .probes import forecast, reading
from .runtime import ResponseCache, cache_key

FIXERS = ("diagnosis", "random", "none", "blind", "all")
DEFAULT_FIXERS = FIXERS[:3]
WORKSHEET_ESTIMATE = 300


class Estimate:
    def __init__(self, run_dir):
        self.cache = ResponseCache(run_dir, read_only=True) if run_dir else None
        self.seen = set()
        self.calls = self.tokens = 0
        rows = load_jsonl(SNAPSHOTS.with_name("calls.jsonl"))
        self.fast, self.deliberate = (int(median(row["completion_tokens"] for row in rows
                                    if row["mode"] == mode and row.get("completion_tokens") is not None))
                                     for mode in ("fast", "deliberate"))

    def cached(self, route, payload):
        return self.cache.get(route, payload) if self.cache else None

    def request(self, prompt, mode, seed=7):
        is_reading = mode == "reading"
        payload = reading_payload(prompt, seed) if is_reading else worksheet_payload(prompt, mode, seed)
        route = "/chat/completions"
        key = cache_key(route, payload)
        # The live cache shares an exact request across probes and setups.
        if key in self.seen:
            return
        self.seen.add(key)
        if not is_reading and self.cached("worksheet-result-v1", payload) is not None:
            return
        initial = self.cached(route, payload)
        if initial is None:
            self.calls += 1
            self.tokens += (READING_BUDGET if is_reading else self.deliberate if mode.startswith("thinking_unbudgeted")
                            else THINKING_BUDGET if mode.startswith("thinking_budget") else WORKSHEET_ESTIMATE)
        if mode.startswith("thinking_budget"):
            # Completion text is generated at runtime. A finished cached chat needs no forced close.
            choice = ((initial or {}).get("choices") or [{}])[0]
            content = ((choice.get("message") or {}).get("content") or "").strip()
            usage = (initial or {}).get("usage") or {}
            needs_close = initial is None or (not content or content.startswith("<think>") and "</think>" not in content) and (
                choice.get("finish_reason") == "length" or usage.get("completion_tokens", 0) >= THINKING_BUDGET)
            if needs_close and self.cached("worksheet-forced-v1", payload) is None:
                self.calls += 1
                self.tokens += WORKSHEET_ESTIMATE

    def setup(self, boards, setup, mode, stages):
        example = worked_example(setup)
        reading_example = example if setup.targeted_example in reading.KINDS else None
        worksheet_example = example if reading_example is None else None
        for board in boards:
            if "reading" in stages:
                for *_, query in reading.tasks(board, setup, reading_example):
                    self.request(query, "reading")
            if set(stages) - {"reading"}:
                self.request(forecast.worksheet_prompt(board, setup, mode != "worksheet", worksheet_example), mode)
            if "timing" in stages and setup.thinking_mode is not None:
                self.request(forecast.worksheet_prompt(board, setup, False, worksheet_example), "worksheet")

    def totals(self):
        return self.calls, self.tokens

    def since(self, label, before=(0, 0)):
        calls, tokens = (now - old for now, old in zip(self.totals(), before))
        print(f"  {label}: {calls:,} Qwen calls, {tokens:,} generated tokens")

    def intro(self):
        print("Dry run | cache misses only | no model calls made")
        print(f"Tokens per miss: reading up to {READING_BUDGET} (historical fast-action median {self.fast}), "
              f"unbudgeted {self.deliberate}, "
              f"worksheet/forced close {WORKSHEET_ESTIMATE}, budgeted chat {THINKING_BUDGET}.")
        print("Budgeted cache misses assume a forced close; unplanned retries and fixer API tokens are excluded.")


def smoke_plan(boards, stages, mode, run_dir):
    estimate = Estimate(run_dir)
    estimate.intro()
    print(f"Train smoke | {len(boards)} boards | player={mode}")
    for stage in stages:
        probe = Estimate(run_dir)
        probe.setup(boards, Setup(), mode, (stage,))
        probe.since(stage)
    estimate.setup(boards, Setup(), mode, stages)
    estimate.since("combined (shared worksheet)")


def planned_candidates(name):
    if name == "all":
        return [Setup("lanes", True, "slow", True, 250)]
    if name == "none":
        return []
    first = replace(Setup(), targeted_example={"diagnosis": "wrapping", "random": "fast", "blind": "count"}[name])
    second = (replace(first, worksheet_procedure=True) if name == "diagnosis"
              else replace(first, thinking_mode=250))
    return [first, second, replace(second, board_format="lanes")]


def suite_plan(max_rounds, fixers, mode, run_dir):
    if not 1 <= max_rounds <= 3:
        raise ValueError("--max-rounds must be between 1 and 3 for the bounded run")
    estimate = Estimate(run_dir)
    estimate.intro()
    directory = Path(run_dir) if run_dir else None
    train, val, test = (get_boards(split) for split in ("train", "val", "test"))
    stages = ("reading", "forecast", "decide", "timing")
    print(f"Worksheet experiment | {len(test)} test boards | all {len(WORKSHEET_VARIANTS)} variants")
    for variant in WORKSHEET_VARIANTS:
        before = estimate.totals()
        recorded = ({row["key"] for row in load_jsonl(directory / "worksheet" / f"{variant}.jsonl")}
                    if directory else set())
        for board in test:
            job = worksheet_job(board, variant, train)
            if job["key"] not in recorded:
                estimate.request(job["prompt"], variant, job["seed"])
        estimate.since(variant, before)
    estimate.since("worksheet experiment total")
    start_loops = estimate.totals()
    round_label = "round" if max_rounds == 1 else "rounds"
    print(f"DTF validation | {len(val)} boards | player={mode} | up to {max_rounds} {round_label}")
    print("Without frozen manifests, validation and final use a projected repair path.")
    setups = []
    projected = False
    for fixer in fixers:
        before = estimate.totals()
        manifest_path = directory / f"{fixer}.frozen.json" if directory else None
        manifest = (json.loads(manifest_path.read_text()) if manifest_path and manifest_path.exists()
                    and manifest_path.stat().st_size else None)
        if manifest and manifest.get("player_mode") == mode:
            setups.append(Setup(**manifest["setup"]))
        else:
            projected = True
            estimate.setup(val, Setup(), mode, stages)
            candidates = planned_candidates(fixer)[:max_rounds]
            for candidate in candidates:
                estimate.setup(val, candidate, mode, stages)
            setups.append(candidates[-1] if candidates else Setup())
        estimate.since(fixer, before)
    estimate.since("DTF loops total", start_loops)
    start_final = estimate.totals()
    label = "projected distinct setups" if projected else "frozen distinct setups"
    print(f"Final evaluation | {len(test)} test boards | {len(set(setups))} {label}")
    for setup in dict.fromkeys(setups):
        estimate.setup(test, setup, mode, stages)
    estimate.since("final test total", start_final)
    estimate.since("grand total")
    tokens = estimate.tokens
    if tokens >= 5_000_000:
        print("Above the 5,000,000-token target. Reduce DTF rounds or optional fixers. "
              "If the worksheet experiment dominates, a smaller test sample or fewer variants needs approval.")
    else:
        print("Below the 5,000,000-token target.")
    print(f"One hour would require at least {tokens / 3600:,.0f} aggregate generated tokens/s "
          "at this estimate, excluding prefill, network and replay.")
