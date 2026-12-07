"""Logical wall-time episode simulator. No oracle or model transport here."""
import json
import math
import sys
from age_study.common import make_env, player_y, plain


def wait_turns(elapsed_seconds, seconds_per_turn):
    if not math.isfinite(elapsed_seconds) or elapsed_seconds<0 or seconds_per_turn<=0:
        raise ValueError('Invalid timing')
    return int(elapsed_seconds/seconds_per_turn)


def should_refresh(policy, waits, already_refreshed):
    return policy=='freshness' and waits>=1 and not already_refreshed


def serve(seed,difficulty='E',supplementary=False):
    if (seed not in ((5,6) if supplementary else (0,1,2,3)) or difficulty not in ('E','H')
            or (supplementary and difficulty!='H')):raise ValueError('Unexpected episode split')
    env,actual=make_env(difficulty,seed);turns=collisions=0;goal=False;trace=[];score=None
    def snapshot():
        return dict(observation=plain(env.observe()),turns=turns,collisions=collisions,goal=goal,
                    terminal=bool(env.terminal),y=player_y(env),score=score,actual_seed=actual)
    print(json.dumps(snapshot()),flush=True)
    for line in sys.stdin:
        req=json.loads(line)
        if req.get('close'):break
        actions=req['actions']
        if len(actions)>100 or any(a not in 'UDS' for a in actions):raise ValueError('Bad action')
        applied=[]
        for a in actions:
            if env.terminal:break
            before=player_y(env);_,done,score,hit=env.step(a);score=float(score)
            turns+=1;collisions+=int(hit);goal=bool(done and a=='U' and before==8)
            entry=dict(turn=turns,action=a,collision=bool(hit),y=player_y(env),score=score,terminal=bool(done))
            trace.append(entry);applied.append(entry)
        print(json.dumps(dict(snapshot(),applied=applied)),flush=True)


if __name__=='__main__':serve(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'E',len(sys.argv)>3 and sys.argv[3]=='--supplementary')
