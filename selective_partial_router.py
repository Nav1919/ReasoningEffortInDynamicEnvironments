"""Gate Qwen routing to uncertain or constrained public-belief decisions."""
from freeway_risk_planner import risk_layers


def routing_gate(view,belief,seconds_per_turn=4,expected_medium_seconds=2.3,expected_router_seconds=.7):
    y=view['player_y'];layer=risk_layers(belief,1)[0]
    risks={a:round(layer[max(0,min(9,y+d))],6) for a,d in [('U',1),('S',0),('D',-1)]}
    ambiguous=any(0<r<1 for r in risks.values())
    constrained=risks['U']>0 and risks['S']>0
    time_fits=expected_medium_seconds+expected_router_seconds<seconds_per_turn
    return dict(invoke=bool((ambiguous or constrained) and time_fits),risks=risks,
                ambiguous=ambiguous,constrained=constrained,time_fits=time_fits)
