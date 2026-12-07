import unittest
from freeway_partial_observation import Belief
from freeway_risk_planner import risk_layers,choose

class TestRisk(unittest.TestCase):
    def test_unknown_prior_and_observed_empty_lane(self):
        view=dict(turn=0,player_y=0,visible_lanes=[1],cars=[])
        b=Belief(True);b.observe(view)
        self.assertEqual(risk_layers(b,1)[0][1],0.)
        self.assertEqual(risk_layers(b,1)[0][2],.25)
        self.assertEqual(choose(view,b),'U')
