"""Decoder parity with actual simulator states; no model calls or held-out seeds."""
import copy
import json
import unittest
import realtimegym
from freeway_observation import decode,prompt


class GroundedObservation(unittest.TestCase):
    def test_candidate_groups_contain_only_current_destination_lanes(self):
        env,_,_=realtimegym.make('Freeway-v0',seed=0,render=False);obs,_=env.reset()
        for _ in range(3):obs,_,_,_=env.step('U')
        text=prompt(obs,1,local=True)
        up=text.split('U destination_y=4; CURRENT cars only:\n')[1].split('\n\nS destination_y=3')[0]
        self.assertIn('-1 | right | 1 | 1 | 1 | 1 | [-1]',up)
        self.assertNotIn('left',up)
        self.assertNotIn('next_cells',up)
        self.assertIn('Synthetic rule examples',text)

    def test_public_decoding_matches_actual_cells_and_timers(self):
        seen=set()
        for seed in (0,1,2,3):
            env,_,_=realtimegym.make('Freeway-v0',seed=seed,render=False)
            obs,_=env.reset()
            for turn in range(80):
                before=copy.deepcopy(obs)
                decoded=decode(obs)
                actual=sorted([c for c in env.cars if c[0] is not None],key=lambda c:9-c[1])
                for row,car in zip(decoded['cars'],actual):
                    x,y,timer,velocity,length=car
                    self.assertEqual(row['lane_y'],9-y)
                    self.assertEqual(row['head_cell'],x-4)
                    self.assertEqual(row['length_cells'],length)
                    self.assertEqual(row['turns_until_move'],int(timer)+1)
                    self.assertEqual(row['cells_per_move'],1 if abs(velocity)>=1 else int(abs(1/velocity)))
                    seen.add((row['move_period_turns'],row['cells_per_move'],row['turns_until_move']))
                self.assertEqual(obs,before)
                obs,done,_,_=env.step('USUDS'[turn%5])
                if done:break
        self.assertTrue(any(period>1 and countdown>1 for period,_,countdown in seen))
        self.assertTrue(any(distance>1 for _,distance,_ in seen))

    def test_no_future_feedback_or_oracle_labels(self):
        env,_,_=realtimegym.make('Freeway-v0',seed=0,render=False);obs,_=env.reset()
        feedback=[{'turn':0,'collision':False},{'turn':1,'marker':'FUTURE_LEAK'}]
        text=prompt(obs,1,feedback)
        self.assertNotIn('FUTURE_LEAK',text)
        self.assertIn('INTEGER CELLS',text)
        self.assertNotIn('safe_actions',text)
        self.assertNotIn('oracle',text)

    def test_reset_loop_is_preserved_in_past_feedback(self):
        env,_,_=realtimegym.make('Freeway-v0',seed=0,render=False);obs,_=env.reset()
        for _ in range(4):obs,_,_,collision=env.step('U')
        self.assertTrue(collision)
        feedback=[{'turn':4,'action':'U','collision':True,'player_before':3,'player_after':0}]
        text=prompt(obs,1,feedback)
        self.assertIn('"collision": true',text)
        self.assertIn('"player_before": 3',text)


if __name__=='__main__':unittest.main()
