# Fixture client for exercising the DTF probes and loop without inference.
# Script predictable replies from saved boards, including a format failure.
# Run: python -m unittest discover -s dtf/tests -v
# Consumers: dtf/tests/test_dtf.py (https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/66).

"""Script a worksheet oracle and a reading-format failure for offline checks.
Import FakeModel(boards). Inputs: fixture snapshots. Outputs: fake replies and tokens.
"""
import json

from age_study.worksheet.answer_key import true_worksheet
from age_study.worksheet.examples import render_worksheet

from dtf.clients import Reply
from dtf.probes import reading


class FakeModel:
    def __init__(self, boards):
        self.reading_answers = {}
        self.worksheets = {}
        for board in boards:
            for fmt in reading.FORMATS:
                for kind, (question, truth) in reading.questions(board).items():
                    wrong = (not truth) if type(truth) is bool else truth + 100
                    self.reading_answers[reading.prompt(board, fmt, kind, question)] = (
                        wrong if fmt == "json" else truth)
                self.worksheets[reading.render(board, fmt)] = render_worksheet(
                    true_worksheet(board["observation"]))
        self.calls = 0
        self.completion_tokens = 0

    def complete(self, prompt, *, thinking):
        self.calls += 1
        self.completion_tokens += 32
        if "Reading question (" in prompt:
            key = "Reading question (" + prompt.rsplit("Reading question (", 1)[1]
            return Reply(json.dumps(dict(answer=self.reading_answers[key])), 32)
        board = prompt.split("\n\nWorksheet instructions", 1)[0]
        return Reply(self.worksheets[board], 32)
