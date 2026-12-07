import unittest
from unittest.mock import patch
from freeway_lookahead import plan


class LookaheadTest(unittest.TestCase):
    @patch('freeway_lookahead.forecast',return_value=[{4},{2,3,4,5},set()])
    def test_retreat_before_trap(self,_):
        obs={'state':{'player_states':3},'game_turn':0}
        self.assertEqual(plan(obs,3)[0],'D')
