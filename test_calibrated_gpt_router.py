import unittest
from calibrated_gpt_router import deterministic, request


class RubricTests(unittest.TestCase):
    def test_effort_respects_urgency_and_ambiguity(self):
        f=dict(player_y=3,blocked_next=['U','S'],age_turns=0,seconds_per_turn=4,
               expected_actor_seconds={'low':1.5,'medium':1.8,'high':2.4})
        self.assertEqual(deterministic(f),'high')
        self.assertEqual(deterministic(dict(f,blocked_next=['U'])),'medium')
        self.assertEqual(deterministic(dict(f,blocked_next=[])),'low')
        self.assertEqual(deterministic(dict(f,age_turns=2)),'low')
        self.assertEqual(deterministic(dict(f,seconds_per_turn=1)),'low')
        self.assertFalse(request(f)['think'])
