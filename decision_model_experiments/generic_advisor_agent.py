# Supply fixed mechanics advice as a no-model control for the learned advisor.
# Import GenericAdvisorAgent and call advise(observation). It returns its configured
#   mechanics text on every observation.
# Tests: tests/test_generic_advisor_agent.py and tests/test_experiment_runner.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58

"""Return one fixed Freeway advice string. No model call is made.

The generic advisor is the control for a learned advisor. Every call returns
the same mechanics and failure-mode text, so the advice does not depend on
the current car positions. The runner still reveals it a few tokens at a time
and asks for it again after that text has been fully shown.

Import: `from decision_model_experiments.generic_advisor_agent import GenericAdvisorAgent`
Call: `GenericAdvisorAgent().advise(observation) -> str`
`last_result` stays None because there is no generation to log.

Tests: `python -m unittest tests.test_generic_advisor_agent -v`
"""

# Fixed advice for every state. It describes dynamics that survive car motion:
# who moves first, which car attributes stay fixed, and the failures that
# throw away a crossing. It does not name a head position or a next action.
GENERIC_FREEWAY_ADVICE = (
    "Cross to y=9 from y=0. Staying until turn 100 loses. "
    "The player stays at x=0 and moves before the cars. "
    "Up enters the lane above, down leaves the current lane, and staying holds this lane. "
    "A lane is safe only when no car body will cover x=0 there after every car moves by its speed. "
    "Cars wrap around the board, so a car at the far edge can reach x=0 on the next step. "
    "Direction, speed, and length stay fixed until a collision; the head position does not. "
    "Fast lanes close a gap in fewer turns, so wait those out instead of stepping into a shrinking gap. "
    "Moving into a car resets the player and the traffic and throws away every lane already gained. "
    "Staying is not safe when the current lane will be occupied. "
    "Step back only when this lane will be hit and the lane behind will stay clear. "
    "Do not wait forever for a perfectly open road."
)


class GenericAdvisorAgent:
    """Hand the decision model the same Freeway advice on every call."""

    def __init__(self, advice=None):
        self.advice = GENERIC_FREEWAY_ADVICE if advice is None else advice
        self.last_result = None

    def advise(self, observation) -> str:
        """Return the fixed advice. The observation is not used."""
        return self.advice
