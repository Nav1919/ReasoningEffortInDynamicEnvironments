import unittest
from freeway_partial_observation import Belief,step_car


class TestBelief(unittest.TestCase):
    def test_phase_inferred_from_public_motion(self):
        car=dict(id='1:0',lane_y=1,head_cell=-1,direction='right',cells_per_move=1,move_period_turns=3,length_cells=1)
        view=dict(turn=0,player_y=0,visible_lanes=[1],cars=[car]);b=Belief(True);b.observe(view)
        self.assertEqual(len(b.cars['1:0'][1]),3)
        b.observe(dict(view,turn=1,cars=[dict(car,head_cell=0)]))
        self.assertEqual(b.cars['1:0'][1],{(0,3)})
        self.assertIn(2,b.forecast(1)[0])
        b.observe(dict(view,turn=2),reset=True)
        self.assertEqual(len(b.cars['1:0'][1]),3)
