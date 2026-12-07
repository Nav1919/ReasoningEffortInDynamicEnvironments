"""Approximate risk-sensitive planning under public observation uncertainty."""
from freeway_partial_observation import step_car


def risk_layers(belief,horizon,unknown_risk=.25):
    """Marginal lane collision estimates, uniform phase hypotheses.

    Independence across cars is an approximation; unknown lanes use a fixed
    prior, not hidden simulator state. These are not calibrated probabilities.
    """
    states={k:(c,set(s)) for k,(c,s) in belief.cars.items()};layers=[]
    for _ in range(horizon):
        safe={y:1. if y in belief.known_lanes else 1.-unknown_risk for y in range(1,9)}
        for k,(c,s) in states.items():
            s={step_car(c,h,t) for h,t in s};states[k]=(c,s)
            sign=1 if c['direction']=='right' else -1
            fraction=sum(any(h-sign*i==0 for i in range(c['length_cells'])) for h,t in s)/len(s)
            safe[c['lane_y']]*=1-fraction
        layers.append({0:0.,9:0.,**{y:1-p for y,p in safe.items()}})
    return layers


def choose(view,belief,horizon=12):
    """Finite-horizon expected utility with explicit collision penalty."""
    layers=risk_layers(belief,min(horizon,100-view['turn']));values={y:0. for y in range(10)}
    first={}
    for layer in reversed(layers):
        nxt={9:0.};first={}
        for y in range(9):
            best=None
            for a,d in [('U',1),('S',0),('D',-1)]:
                target=max(0,min(9,y+d));p=layer[target]
                value=20. if target==9 else (1-p)*(target-y-.1+.95*values[target])-p*(6+y)
                if best is None or value>best[0]:best=(value,a)
            nxt[y],first[y]=best
        values=nxt
    return first.get(view['player_y'],'S')


def public_summary(view,belief):
    """Identical remembered information available to planner and models."""
    return dict(current=view,known_lanes=sorted(belief.known_lanes),
        hypotheses=[dict(car=c,possible_head_phase=sorted(s)) for _,(c,s) in sorted(belief.cars.items())])
