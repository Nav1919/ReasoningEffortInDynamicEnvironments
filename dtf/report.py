# Diagnose the first stage below its threshold. Use scores and examples
# from validation when forming repair suggestions.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Find the first failing validation stage. Import make_report(results, thresholds).
Inputs: probe scores and cutoffs. Output: deterministic JSON-able diagnosis.
"""
import json
from pathlib import Path

STAGES = ("reading", "forecast", "decide", "timing")


def load_thresholds():
    config = Path(__file__).with_name("config") / "thresholds.json"
    with config.open() as stream:
        values = json.load(stream)
    return {stage: values[stage] for stage in STAGES}


def make_report(probe_results, thresholds):
    scores = {stage: probe_results[stage]["score"] for stage in STAGES}
    available = [value for value in scores.values() if value is not None]
    first = next((stage for stage, value in scores.items()
                  if stage in thresholds and (value is None or value < thresholds[stage])), None)
    weakest = None
    examples = []
    if first:
        result = probe_results[first]
        scored = {key: value for key, value in result.get("subcategories", {}).items() if value is not None}
        weakest = min(scored, key=lambda key: (scored[key], key)) if scored else None
        # Give the fixer examples from distinct validation boards, prioritizing
        # the weakest subcategory and using a stable tie order.
        candidates = [item for item in result.get("examples", ()) if item.get("split") == "val"]
        candidates.sort(key=lambda item: (item.get("category") != weakest, item["id"],
                                          json.dumps(item, sort_keys=True)))
        seen = set()
        for item in candidates:
            if item["id"] not in seen:
                examples.append(item)
                seen.add(item["id"])
            if len(examples) == 5:
                break
    return dict(scores=scores, overall_score=sum(available) / len(available) if available else None,
                first_failing_stage=first, weakest_category=weakest, examples=examples)
