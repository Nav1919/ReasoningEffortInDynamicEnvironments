"""Public-observation multi-turn Freeway planner. No simulator or seed lookup."""
from freeway_observation import decode


def forecast(observation, horizon):
    """Occupied lanes over future updates, assuming collision-free continuation."""
    if not 1<=horizon<=100:raise ValueError('Invalid horizon')
    cars=decode(observation)['cars'];layers=[]
    for _ in range(horizon):
        blocked=set()
        for car in cars:
            head=car['head_cell'];direction=1 if car['direction']=='right' else -1
            if head<-4:head=4
            elif head>4:head=-4
            else:
                car['turns_until_move']-=1
                if car['turns_until_move']==0:
                    head+=direction*car['cells_per_move'];car['turns_until_move']=car['move_period_turns']
            car['head_cell']=head
            if any(head-direction*i==0 for i in range(car['length_cells'])):blocked.add(car['lane_y'])
        layers.append(blocked)
    return layers


def plan(observation, horizon=24):
    """Layered search over player lanes with a shared deterministic forecast."""
    y=int(observation['state']['player_states']);remaining=100-int(observation['game_turn'])
    horizon=min(horizon,remaining)
    if horizon<=0:return ''
    reachable={y:''};best=''
    for blocked in forecast(observation,horizon):
        nxt={}
        for lane,path in reachable.items():
            for action,delta in [('U',1),('S',0),('D',-1)]:
                target=max(0,min(9,lane+delta))
                if target==9:return path+action
                if target not in blocked and target not in nxt:nxt[target]=path+action
        if not nxt:break
        best=nxt[max(nxt)];reachable=nxt
    return best or 'S'
