"""Verify public one-step mechanics against development simulator transitions."""
import copy,unittest
import realtimegym
from observation_control import predicted_occupancy,choose


class PositiveControl(unittest.TestCase):
    def test_predicted_collision_matches_actual_development_steps(self):
        for seed in (0,1,2,3):
            env,_,_=realtimegym.make('Freeway-v0',seed=seed,render=False);obs,_=env.reset()
            for turn in range(70):
                occupancy=predicted_occupancy(obs);y=int(obs['state']['player_states'])
                for action,target in [('U',min(9,y+1)),('S',y),('D',max(0,y-1))]:
                    trial=copy.deepcopy(env);_,_,_,collision=trial.step(action)
                    self.assertEqual(0 in occupancy.get(target,[]),bool(collision))
                obs,done,_,_=env.step('UUSDS'[turn%5])
                if done:break
    def test_collision_cycle_can_be_escaped_without_private_state(self):
        env,_,_=realtimegym.make('Freeway-v0',seed=0,render=False);obs,_=env.reset()
        for _ in range(3):obs,_,_,_=env.step('U')
        self.assertEqual(choose(obs),'S')

if __name__=='__main__':unittest.main()
