# Summarize parsing, retry, and generation usage from worksheet smoke records.
# Import summarize(records). Records supply format and usage fields, and the summary retains
# unavailable token measurements.
# Related checks: age_study/worksheet/tests/test_worksheet_experiment.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).
# Phase 2D testing gap: direct mixed-status and absent-usage aggregation assertions.

"""Summarize worksheet smoke records. Import summarize(records).
Inputs: records with parse, retry, cap and total-token fields. Output: counts and percentages.
"""
from collections import Counter
from statistics import median


def summarize(records):
    records = list(records)
    n = len(records)
    counts = Counter("valid" if record["format_ok"] else "malformed" for record in records)
    tokens = [row["total_tokens"] for row in records if row["total_tokens"] is not None]

    def percent(count):
        return 100 * count / n if n else None

    return dict(n=n, parsed_pct=percent(sum(record["parse"]["answer"] is not None for record in records)),
                format_ok_pct=percent(counts["valid"]),
                retried_pct=percent(sum(record["retried"] for record in records)),
                cap_hit_pct=percent(sum(record["cap_hit"] for record in records)),
                malformed=counts["malformed"], token_counts=len(tokens),
                median_total_tokens=median(tokens) if tokens else None,
                max_total_tokens=max(tokens) if tokens else None)
