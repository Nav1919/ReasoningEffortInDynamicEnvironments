"""Observation-only positive control, separate from every LLM policy.

Run: python observation_control.py --seeds 0 1 > NEW_REPORT.json
Predict one car update from public cells/timers, choose U/S/D greedily, then
reobserve. No model, seed lookup, simulator clone, route oracle or LLM fallback.
Timing is zero-inference logical turns, not a wall-clock LLM measurement.
"""
import argparse,json
from freeway_observation import decode


def predicted_occupancy(observation):
    lanes={lane:[] for lane in range(1,9)}
    for car in decode(observation)['cars']:
        head=car['head_cell'];sign=1 if car['direction']=='right' else -1
        if head<-4:head=4
        elif head>4:head=-4
        elif car['turns_until_move']==1:head+=sign*car['cells_per_move']
        lanes[car['lane_y']].extend(head-sign*i for i in range(car['length_cells']))
    return lanes


def choose(observation):
    y=int(observation['state']['player_states'])
    if y==8:return 'U'
    occupied=predicted_occupancy(observation)
    for action,target in [('U',min(9,y+1)),('S',y),('D',max(0,y-1))]:
        if 0 not in occupied.get(target,[]):return action
    return 'S'


def run(seed):
    if type(seed) is not int or seed not in (0,1,2,3):raise ValueError('Development starts only')
    import realtimegym
    env,actual,_=realtimegym.make('Freeway-v0',seed=seed,render=False)
    obs,_=env.reset();actions=[];collisions=0;success=False
    for _ in range(100):
        before=int(obs['state']['player_states']);action=choose(obs)
        obs,done,score,collision=env.step(action)
        actions.append(action);collisions+=int(collision)
        if done:
            success=action=='U' and before==8;break
    return {'requested_seed':seed,'real_seed':int(actual),'actions':''.join(actions),
        'turns':len(actions),'success':success,'score':float(score),'collisions':collisions}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seeds',nargs='+',type=int,required=True);args=parser.parse_args()
    print(json.dumps({'kind':'observation_only_positive_control','model_calls':0,
        'timing_mode':'zero_inference_logical_turns','not_llm_performance':True,
        'runs':[run(seed) for seed in args.seeds]},indent=2))
