"""Offline development episode diagnostics; never supplies a policy or model.

Run: python audit_freeway_failures.py EPISODE.json ... > NEW_REPORT.json
Replays actions, measures collision loops and fresh-vs-applied safety, and
searches a bounded simulator-reference route. The search uses simulator state
solely as an analysis reference, not as an LLM input or experimental result.
"""
import argparse,collections,copy,json
import realtimegym
from replay_freeway import replay


def reference_route(seed,max_nodes=20000,max_depth=40):
    env,_,_=realtimegym.make('Freeway-v0',seed=seed,render=False);env.reset()
    queue=collections.deque([(env,'')]);seen=set();nodes=0
    while queue and nodes<max_nodes:
        current,path=queue.popleft()
        key=str((current.pos,current.cars))
        if key in seen:continue
        seen.add(key);nodes+=1
        if len(path)>=max_depth:continue
        for action in 'USD':
            trial=copy.deepcopy(current);before=trial.pos
            _,done,_,_=trial.step(action)
            if done and before==1 and action=='U':return {'found':True,'actions':path+action,'nodes':nodes}
            if not done:queue.append((trial,path+action))
    return {'found':False,'nodes':nodes,'limit_nodes':max_nodes,'limit_depth':max_depth}


def diagnose(episode):
    verified=replay(episode)
    env,_,_=realtimegym.make(episode['environment'],seed=episode['requested_seed'],render=False);env.reset()
    states={0:copy.deepcopy(env)};alternatives=[]
    for step in episode['steps']:
        options={}
        for action in 'UDS':
            trial=copy.deepcopy(env);_,_,_,collision=trial.step(action);options[action]=bool(collision)
        if step['collision']:
            alternatives.append({'turn':step['turn'],'chosen':step['action'],
                'fresh_noncollision_actions':[a for a,c in options.items() if not c]})
        env.step(step['action']);states[step['turn']]=copy.deepcopy(env)
    decisions=[]
    for d in episode['decisions']:
        if d.get('status')!='applied' or not d.get('valid_action'):continue
        observed=copy.deepcopy(states[d['observed_turn']]);_,_,_,collision=observed.step(d['parsed_action'])
        actual=episode['steps'][d['applied_turn']-1]
        decisions.append({'id':d['id'],'observed_turn':d['observed_turn'],'applied_turn':d['applied_turn'],
            'age_turns':d['observation_age_turns'],'fresh_action_collision':bool(collision),
            'applied_action_collision':actual['collision']})
    return {'requested_seed':episode['requested_seed'],'replay':verified,
        'actual_actions':dict(collections.Counter(s['action'] for s in episode['steps'])),
        'collisions':alternatives,'applied_decisions':decisions,
        'reference_route':reference_route(episode['requested_seed']),
        'reference_scope':'Offline simulator analysis only; no oracle input supplied to policy.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('episodes',nargs='+');args=parser.parse_args()
    print(json.dumps([diagnose(json.load(open(p))) for p in args.episodes],indent=2))
