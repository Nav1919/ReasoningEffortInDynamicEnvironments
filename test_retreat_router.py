import unittest
from retreat_router import rule,route_request

class TestRetreatRouter(unittest.TestCase):
    def test_medium_only_when_fresh_retreat_and_time(self):
        f=dict(blocked_next=['U','S'],age_turns=0,seconds_per_turn=4,
               expected_actor_seconds={'medium':2},router_allowance_seconds=.6)
        self.assertEqual(rule(f),'medium')
        self.assertEqual(rule(dict(f,blocked_next=['U'])),'low')
        self.assertEqual(rule(dict(f,age_turns=2)),'low')
        self.assertEqual(rule(dict(f,seconds_per_turn=1)),'low')
        self.assertFalse(route_request(f)['think'])
