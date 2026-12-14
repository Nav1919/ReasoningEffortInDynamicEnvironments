# Supply fixed knowledge-work framing as a no-model comparison condition.
# Import DomainKnowledgeAgent and call advise(observation). It accepts the shared
#   advisor interface and returns the same configured text on each call.
# Tests: tests/test_domain_knowledge.py and tests/test_experiment_runner.py.
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58

"""Return one fixed knowledge-work framing of Freeway. No model call is made.

This is the domain control for the generic advisor. Every call returns the
same text, so the wording does not depend on the current car positions.
The mechanics match the generic advice: goal, deadline, who moves first,
what stays fixed, wrap, and the failures that throw away progress. The
difference is the framing. Stages, a deliverable, a deadline, and incoming
work items replace the game wording, because the decision model was trained
on knowledge work.

The runner reveals the text a few tokens at a time and asks for it again
after that text has been fully shown. Select this mode with `--domain`.

Import: `from decision_model_experiments.domain_knowledge import DomainKnowledgeAgent`
Call: `DomainKnowledgeAgent().advise(observation) -> str`
`last_result` stays None because there is no generation to log.

Tests: `python -m unittest tests.test_domain_knowledge -v`
"""

# Same durable facts as GENERIC_FREEWAY_ADVICE, told as knowledge work.
# y is a stage of one deliverable. x=0 is the column that deliverable stays in.
# Cars are incoming work items. A collision is a conflict that resets the
# deliverable. Turn 100 is the deadline. Up advances a stage, down returns a
# stage, and staying holds the current stage. The text does not name a head
# position or a next action for one snapshot.
DOMAIN_KNOWLEDGE_ADVICE = (
    "This is a knowledge-work routing task. "
    "Finish the deliverable by advancing it from stage y=0 to stage y=9. "
    "Holding it until turn 100 misses the deadline. "
    "The deliverable stays at x=0 and is routed before the incoming work items move. "
    "Up advances the deliverable into the stage above, down returns it to the stage below, and staying holds this stage. "
    "A stage is clear only when no incoming item will cover x=0 there after every item moves by its speed. "
    "Work items wrap around the queue, so an item at the far edge can reach x=0 on the next step. "
    "Direction, speed, and length stay fixed until a conflict; the head position does not. "
    "Fast items close an opening in fewer turns, so hold those out instead of advancing into a shrinking opening. "
    "Advancing into an item resets the deliverable and the queue and throws away every stage already gained. "
    "Staying is not safe when the current stage will be occupied. "
    "Step back only when this stage will be hit and the stage behind will stay clear. "
    "Do not wait until the deadline for a perfectly empty queue. "
    "state.player_states is the deliverable's stage. "
    "Each state.car_states entry is one incoming work item: stage, head position, direction, speed, and length."
)


class DomainKnowledgeAgent:
    """Hand the decision model the same knowledge-work framing on every call."""

    def __init__(self, advice=None):
        self.advice = DOMAIN_KNOWLEDGE_ADVICE if advice is None else advice
        self.last_result = None

    def advise(self, observation) -> str:
        """Return the fixed framing. The observation is not used."""
        return self.advice
