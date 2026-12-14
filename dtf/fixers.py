# Provide comparable intervention selectors for the repair loop, including
# diagnosis-aware, blinded, random, no-fix, and all-fixes controls.
# Tests: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Choose repairs via chat or deterministic controls. Import the five fixer classes.
Inputs: a validation report, offered menu and history. Output: a proposed intervention.
"""
import json
import os
import random

from .clients import request_chat


def proposal(fix, hypothesis, expected_change):
    return dict(fix=fix, hypothesis=hypothesis, expected_change=expected_change)


class DiagnosisFixer:
    def __init__(self, url, model, key_env="DTF_FIXER_API_KEY", transport=request_chat):
        self.url, self.model = url, model
        self.key = os.environ[key_env]
        self.transport = transport
        self.exchange = None

    def context(self, report, history):
        return dict(report=report, tried=[entry["fix"] for entry in history])

    def choose(self, report, menu, history):
        prompt = ("Choose exactly one named fix from the offered menu. Return a JSON object "
                  "with fix, hypothesis and expected_change. Use a short testable prediction.\n"
                  + json.dumps(dict(context=self.context(report, history), menu=menu), sort_keys=True))
        self.exchange = dict(prompt=prompt, reply=None)
        response = self.transport(self.url, self.key, dict(
            model=self.model, messages=[dict(role="user", content=prompt)], temperature=0))
        self.exchange["reply"] = response
        try:
            return json.loads(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError):
            return proposal(None, "", "")


class BlindFixer(DiagnosisFixer):
    def context(self, report, history):
        return dict(overall_score=report["overall_score"])


class RandomFixer:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def choose(self, report, menu, history):
        return proposal(self.rng.choice(list(menu)) if menu else None,
                        "A randomly selected repair can help.", "Target score rises by at least 0.05.")


class NoFixer:
    def choose(self, report, menu, history):
        return proposal(None, "Measure the default setup.", "Zero change.")


class AllFixes:
    def choose(self, report, menu, history):
        return proposal(list(menu), "The menu interventions can help in combination.",
                        "Target score rises by at least 0.05.")
