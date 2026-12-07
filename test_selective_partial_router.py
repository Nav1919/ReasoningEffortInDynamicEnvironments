import unittest
from unittest.mock import patch
from selective_partial_router import routing_gate

class TestGate(unittest.TestCase):
    @patch('selective_partial_router.risk_layers',return_value=[{0:0,1:0,2:.5,3:0}])
    def test_ambiguous_and_time_budget(self,_):
        self.assertTrue(routing_gate({'player_y':1},None)['invoke'])
        self.assertFalse(routing_gate({'player_y':1},None,seconds_per_turn=1)['invoke'])
        self.assertFalse(routing_gate({'player_y':0},None)['invoke'])
