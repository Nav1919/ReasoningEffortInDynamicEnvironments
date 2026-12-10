# Validate decision_model_experiments/domain_knowledge.py.
# Small in-memory inputs check the default and supplied fixed text without model calls.
# Run: python -m unittest discover -s tests -p test_domain_knowledge.py -v
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58

# Offline checks for the fixed knowledge-work framing. No model client is involved.
import unittest

from decision_model_experiments.domain_knowledge import (
    DOMAIN_KNOWLEDGE_ADVICE,
    DomainKnowledgeAgent,
)
from decision_model_experiments.generic_advisor_agent import GENERIC_FREEWAY_ADVICE


class DomainKnowledgeTests(unittest.TestCase):
    def test_every_call_returns_the_same_knowledge_work_framing(self):
        advisor = DomainKnowledgeAgent()
        first = advisor.advise({"state": {"player_states": 0}})
        second = advisor.advise({"state": {"player_states": 4, "car_states": [[1, 2, "left", 3, 4]]}})
        self.assertEqual(first, DOMAIN_KNOWLEDGE_ADVICE)
        self.assertEqual(second, first)
        self.assertIsNone(advisor.last_result)
        self.assertIn("knowledge-work", first)
        self.assertIn("deliverable", first)
        self.assertIn("deadline", first)
        self.assertIn("y=9", first)
        self.assertIn("turn 100", first)
        self.assertIn("wrap", first)
        self.assertIn("x=0", first)
        self.assertIn("state.player_states", first)
        self.assertIn("state.car_states", first)
        self.assertNotEqual(first, GENERIC_FREEWAY_ADVICE)

    def test_a_supplied_string_replaces_the_default(self):
        advisor = DomainKnowledgeAgent(advice="custom knowledge-work framing")
        self.assertEqual(advisor.advise(None), "custom knowledge-work framing")


if __name__ == "__main__":
    unittest.main()
