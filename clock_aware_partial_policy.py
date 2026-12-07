"""Frozen low-dimensional timing policy, calibrated on development only."""
import json
import statistics
from freeway_partial_observation import Belief
from freeway_risk_planner import risk_layers

ARMS=(('memoryless','low'),('memoryless','medium'),('history','low'),('history','medium'))


def public_features(serialized):
    s=json.loads(serialized);b=Belief(True);b.known_lanes=set(s['known_lanes'])
    b.cars={str(i):(r['car'],{tuple(x) for x in r['possible_head_phase']}) for i,r in enumerate(s['hypotheses'])}
    y=s['current']['player_y'];layer=risk_layers(b,1)[0]
    risks={a:round(layer[max(0,min(9,y+d))],6) for a,d in [('U',1),('S',0),('D',-1)]}
    return dict(risks=risks,complex=risks['U']>0 or any(0<r<1 for r in risks.values()))


def calibrate(cases,timed,results):
    """Choose best mean utility for clock and coarse public complexity.

    Fall back to clock-only when a development subgroup has fewer than six
    cases. No validation rows accepted. Tie favors lower latency then low.
    """
    if any(c['seed'] not in range(4) for c in cases):raise ValueError('Development only')
    features={c['id']:public_features(c['history']) for c in cases};mapping={};clock={};counts={};means={}
    def best(rows):
        vals={a:[] for a in ARMS};lat={a:[] for a in ARMS};ids={r['id'] for r in rows}
        for row in rows:
            for r in row['rows']:vals[(r['memory'],r['effort'])].append(r['utility'])
        for r in results:
            if r['id'] in ids:lat[(r['memory'],r['effort'])].append(r['elapsed_seconds'])
        scores={a:statistics.mean(v) for a,v in vals.items()}
        selected=max(ARMS,key=lambda a:(scores[a],-statistics.mean(lat[a]),a[1]=='low'))
        return list(selected),{':'.join(a):scores[a] for a in ARMS}
    for tick in (1,4):
        rows=[r for r in timed if r.get('tick')==tick and r['status']=='scored'];clock[str(tick)],means[str(tick)]=best(rows)
        for group in (False,True):
            key=f'{tick}:{int(group)}';subset=[r for r in rows if features[r['id']]['complex']==group];counts[key]=len(subset)
            if len(subset)>=6:mapping[key],means[key]=best(subset)
            else:mapping[key]=clock[str(tick)]
    return dict(clock_only=clock,clock_and_state=mapping,group_counts=counts,development_mean_utility=means)


def select(config,tick,features):
    if tick not in (1,4):raise ValueError('Unsupported clock')
    return tuple(config['clock_and_state'][f'{tick}:{int(features["complex"])}'])
