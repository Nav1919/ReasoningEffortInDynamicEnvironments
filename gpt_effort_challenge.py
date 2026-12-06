"""Select development-only cases and score fresh GPT actions against physics."""
from collections import Counter
from age_study.common import make_env, plain, player_y, step_outcome, split_of
from age_study.replay import evaluate


def label_case(row):
    if split_of(row['seed']) != 'train' or row['split'] != 'train':
        raise ValueError('Development only')
    env,_=make_env(row['difficulty'],row['seed'],row['prefix'])
    y=player_y(env)
    safe={a:not step_outcome(env,a)[1] for a in 'USD'}
    utility={a:evaluate(env,y,0,a,5)['utility'] for a in 'USD'}
    category='advance' if safe['U'] else 'wait' if safe['S'] else 'retreat' if safe['D'] else 'none'
    best=max(utility[a] for a in 'USD' if safe[a]) if any(safe.values()) else None
    return dict(id=row['id'],seed=row['seed'],split='train',difficulty=row['difficulty'],prefix=row['prefix'],
                observation=plain(env.observe()),safe=safe,utility=utility,category=category,best_safe_utility=best)


def select(rows, excluded=(), per_category=8):
    groups={x:[] for x in ('advance','wait','retreat')}
    counts=Counter(); seen=set();excluded=set(excluded)
    for row in rows:
        if row['seed'] not in range(4) or row['split']!='train' or row['id'] in excluded:continue
        key=(row['difficulty'],row['seed'],row['prefix'])
        if key in seen:continue
        seen.add(key);case=label_case(row);counts[case['category']]+=1
        if case['category'] in groups:groups[case['category']].append(case)
    result=[]
    for category,cases in groups.items():
        used=Counter()
        while cases and sum(used.values())<per_category:
            # Balance seed/difficulty whenever available; prefer one safe option.
            case=min(cases,key=lambda x:(used[(x['seed'],x['difficulty'])],sum(x['safe'].values()),x['id']))
            cases.remove(case);used[(case['seed'],case['difficulty'])]+=1;result.append(case)
    return result,dict(counts)


def score(case,action):
    if action not in ('U','S','D'):
        return dict(valid=False,safe=False,best_safe=False,utility=None)
    safe=case['safe'][action];utility=case['utility'][action]
    return dict(valid=True,safe=safe,best_safe=safe and utility==case['best_safe_utility'],utility=utility)
