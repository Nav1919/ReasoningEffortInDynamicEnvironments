"""Development-only latency-aware routing and paired replay.

The rubric is a hypothesis, not a learned estimate of actor accuracy. No
oracle labels or saved actor answers enter either router at decision time.
"""
import json
import time
import math

from observation_control import predicted_occupancy


def features(observation, age, seconds_per_turn, latency):
    if age < 0 or seconds_per_turn <= 0 or any(not math.isfinite(latency[e]) or latency[e] < 0 for e in ('low','medium','high')):
        raise ValueError('Invalid timing values')
    y = int(observation['state']['player_states'])
    lanes = predicted_occupancy(observation)
    blocked = [a for a, target in [('U',min(9,y+1)),('S',y),('D',max(0,y-1))]
               if 0 in lanes.get(target, [])]
    return dict(player_y=y, blocked_next=blocked, age_turns=age,
                seconds_per_turn=seconds_per_turn, expected_actor_seconds=latency)


def deterministic(f):
    """Escalate only on blocked advance and when another turn isn't expected."""
    if f['age_turns'] or f['expected_actor_seconds']['medium'] >= f['seconds_per_turn']:
        return 'low'
    if 'U' not in f['blocked_next']:
        return 'low'
    if len(f['blocked_next']) >= 2 and f['expected_actor_seconds']['high'] < f['seconds_per_turn']:
        return 'high'
    return 'medium'


def request(f):
    prompt = ('Select GPT reasoning effort, not a game action. Development measurements found '
              'identical actions across effort levels, so default to low. Use medium only '
              'when advancing is blocked, the view is fresh, and medium fits within one turn. '
              'Consider high only if at least two candidate moves are blocked and high fits '
              'within one turn. If the view is older or time is tight, choose low. '
              'Blocked_next is a public-observation estimate, not an answer key. '
              'Reply exactly low, medium or high.\n' + json.dumps(f,sort_keys=True))
    return dict(model='qwen3:8b',think=False,stream=False,keep_alive='20m',
                messages=[dict(role='user',content=prompt)],
                options=dict(seed=7,temperature=0.6,top_p=0.95,num_predict=16,num_ctx=16384))


def replay(snapshot, collected, selected, qwen_seconds):
    """Reuse recorded fixed-effort actors; add measured router overhead.

    This is a counterfactual, not independent inference or live gameplay.
    """
    from age_study.common import make_env, player_y, HORIZON_AFTER_ACTION
    from age_study.replay import evaluate
    env,_=make_env(snapshot['difficulty'],snapshot['seed'],snapshot['prefix'])
    fixed={r['policy']:r for r in collected['policies'] if r['policy'] in ('low','medium','high')}
    if len(fixed)!=3 or any(r['status']!='completed' for r in fixed.values()):
        return {'status':'unscored'}
    candidates={e:(r,0) for e,r in fixed.items()}
    candidates['deterministic']=(fixed[selected['deterministic']],selected['deterministic_seconds'])
    if selected['qwen'] in fixed:
        candidates['qwen_rubric']=(fixed[selected['qwen']],qwen_seconds)
    waits={p:snapshot['age']+int((r['elapsed_seconds']+extra)/snapshot['seconds_per_turn']) for p,(r,extra) in candidates.items()}
    horizon=max(waits.values())+1+HORIZON_AFTER_ACTION
    return {'status':'scored','horizon':horizon,'rows':[
        dict(policy=p,effort=r['effort'],action=r['action'],wait_turns=waits[p],
             elapsed_seconds=r['elapsed_seconds']+extra,
             **evaluate(env,player_y(env),waits[p],r['action'],horizon))
        for p,(r,extra) in candidates.items()]}
