# Validate decision_model_experiments/generic_advisor_agent.py.
# In-memory observations check deterministic default and custom advice without
#   inference.
# Run: python -m unittest discover -s tests -p test_generic_advisor_agent.py -v
# Test PRs: https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments/pull/58

# Offline checks for the fixed Freeway advice. No model client is involved.
import unittest

from decision_model_experiments.generic_advisor_agent import (
    GENERIC_FREEWAY_ADVICE,
    GenericAdvisorAgent,
)


class GenericAdvisorTests(unittest.TestCase):
    def test_every_call_returns_the_same_mechanics_advice(self):
        advisor = GenericAdvisorAgent()
        first = advisor.advise({"state": {"player_states": 0}})
        second = advisor.advise({"state": {"player_states": 4, "car_states": [[1, 2, "left", 3, 4]]}})
        self.assertEqual(first, GENERIC_FREEWAY_ADVICE)
        self.assertEqual(second, first)
        self.assertIsNone(advisor.last_result)
        self.assertIn("y=9", first)
        self.assertIn("wrap", first)
        self.assertIn("collision", first)
        self.assertIn("turn 100", first)
        self.assertIn("moves before the cars", first)

    def test_a_supplied_string_replaces_the_default(self):
        advisor = GenericAdvisorAgent(advice="custom durable advice")
        self.assertEqual(advisor.advise(None), "custom durable advice")


if __name__ == "__main__":
    unittest.main()
