import unittest
from clock_aware_partial_policy import select

class ClockPolicyTest(unittest.TestCase):
    def test_uses_only_clock_and_public_complexity(self):
        config={'clock_and_state':{'1:0':['memoryless','low'],'4:1':['history','medium']}}
        self.assertEqual(select(config,1,{'complex':False}),('memoryless','low'))
        self.assertEqual(select(config,4,{'complex':True}),('history','medium'))
