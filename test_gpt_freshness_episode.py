import unittest
from gpt_freshness_episode import wait_turns,should_refresh

class TestFreshness(unittest.TestCase):
    def test_bounded_refresh(self):
        self.assertEqual(wait_turns(2.1,2),1)
        self.assertEqual(wait_turns(1.99,2),0)
        self.assertTrue(should_refresh('freshness',1,False))
        self.assertFalse(should_refresh('freshness',1,True))
        self.assertFalse(should_refresh('adaptive',2,False))
