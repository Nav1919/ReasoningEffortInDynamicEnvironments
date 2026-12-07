import unittest,json
from partial_snapshot_study import info
from freeway_partial_observation import Belief

class TestSnapshotInfo(unittest.TestCase):
    def test_only_public_fields_and_no_duplicate_cars(self):
        view=dict(turn=0,player_y=0,visible_lanes=[1],cars=[])
        b=Belief(False);b.observe(view);data=json.loads(info(view,b))
        self.assertEqual(set(data),{'current','known_lanes','hypotheses'})
        self.assertEqual(data['known_lanes'],[1]);self.assertNotIn('cars',data['current'])
