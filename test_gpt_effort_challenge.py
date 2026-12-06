import unittest
from gpt_effort_challenge import score


class TestScore(unittest.TestCase):
    def test_safety_and_progress_distinguished(self):
        case={'safe':{'U':False,'S':True,'D':True},'utility':{'U':0,'S':3,'D':2},'best_safe_utility':3}
        self.assertTrue(score(case,'S')['best_safe'])
        self.assertFalse(score(case,'D')['best_safe'])
        self.assertFalse(score(case,'U')['safe'])
        self.assertFalse(score(case,None)['valid'])
