"""Matched development snapshots with history and memoryless public inputs."""
import json
from collections import Counter
from age_study.common import make_env,player_y,step_outcome,plain
from age_study.replay import evaluate
from freeway_partial_observation import project,Belief
from freeway_risk_planner import public_summary


def info(view,belief):
    s=public_summary(view,belief);s['current']={k:v for k,v in s['current'].items() if k!='cars'}
    return json.dumps(s,separators=(',',':'),sort_keys=True)


def build(episodes,per_category=8,*,validation=False,heldout=False):
    if validation and heldout:raise ValueError('Choose exactly one evaluation split')
    allowed=(5,6,7) if heldout else (4,) if validation else range(4)
    groups={c:[] for c in ('advance','wait','retreat')};counts=Counter();seen=set()
    for ep in episodes:
        if ep['difficulty']!='H' or ep['seed'] not in allowed:raise ValueError('Unexpected evaluation split')
        env,_=make_env('H',ep['seed']);history=Belief(True);reset=False;prefix=''
        for row in ep['trace']:
            full=plain(env.observe());view=project(full,1)
            if view!=row['view']:raise ValueError('Source trajectory projection differs')
            history.observe(view,reset);memoryless=Belief(False);memoryless.observe(view)
            current=info(view,memoryless);remembered=info(view,history)
            # Validation deduplicates physical board states across turns and
            # resets; repeated clock values alone don't create new evidence.
            key=(ep['seed'],json.dumps({k:v for k,v in full['state'].items() if k!='game_turn'} if validation or heldout else full,sort_keys=True))
            if key not in seen and current!=remembered:
                seen.add(key);y=player_y(env);safe={a:not step_outcome(env,a)[1] for a in 'USD'}
                cat='advance' if safe['U'] else 'wait' if safe['S'] else 'retreat' if safe['D'] else 'none';counts[cat]+=1
                if cat in groups:
                    utility={a:evaluate(env,y,0,a,5)['utility'] for a in 'USD'}
                    groups[cat].append(dict(id=f'{ep["source"]}-{ep["seed"]}-{len(prefix)}',seed=ep['seed'],difficulty='H',prefix=prefix,
                        category=cat,safe=safe,utility=utility,best_safe_utility=max(utility[a] for a in 'USD' if safe[a]),
                        memoryless=current,history=remembered,source=ep['source'],turn=len(prefix)))
            _,done,score,hit=env.step(row['action']);prefix+=row['action'];reset=bool(hit)
            if reset!=row['collision'] or float(score)!=float(row['score']):raise ValueError('Source trajectory differs')
            if done:break
    out=[]
    for cat,rows in groups.items():
        used=Counter()
        while rows and sum(used.values())<per_category:
            x=min(rows,key=lambda r:(used[r['seed']],sum(r['safe'].values()),r['turn'],r['id']))
            rows.remove(x);used[x['seed']]+=1;out.append(x)
    return out,dict(counts)
