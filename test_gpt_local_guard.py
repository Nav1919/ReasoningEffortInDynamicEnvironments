import unittest
from unittest.mock import patch
from gpt_local_guard import guard


class TestGuard(unittest.TestCase):
    @patch('gpt_local_guard.predicted_occupancy',return_value={3:[0],4:[0],2:[]})
    def test_unsafe_advance_overridden_and_safe_retreat_preserved(self,_):
        obs={'state':{'player_states':3}}
        self.assertEqual(guard(obs,'U')['action'],'D')
        self.assertTrue(guard(obs,'U')['overridden'])
        self.assertFalse(guard(obs,'D')['overridden'])
