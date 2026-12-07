"""Development-only partial observations and local belief-state baselines.

The simulator is unchanged. The projection removes precise timer phase and,
optionally, hides lanes outside a fixed radius. Controllers receive only the
projection and a public collision/reset flag, never the original observation.
"""
from collections import defaultdict
from freeway_observation import decode


def project(full, radius=None):
    board=decode(full);y=board['player_y']
    visible=[lane for lane in range(1,9) if radius is None or abs(lane-y)<=radius]
    counter=defaultdict(int);cars=[]
    for car in board['cars']:
        lane=car['lane_y'];index=counter[lane];counter[lane]+=1
        if lane not in visible:continue
        cars.append(dict(id=f'{lane}:{index}',lane_y=lane,head_cell=car['head_cell'],
            direction=car['direction'],cells_per_move=car['cells_per_move'],
            move_period_turns=car['move_period_turns'],length_cells=car['length_cells']))
    return dict(turn=board['turn'],player_y=y,visible_lanes=visible,cars=cars)


def step_car(car,head,countdown):
    sign=1 if car['direction']=='right' else -1
    if head<-4:head=4
    elif head>4:head=-4
    else:
        countdown-=1
        if countdown==0:head+=sign*car['cells_per_move'];countdown=car['move_period_turns']
    return head,countdown


class Belief:
    def __init__(self,remember):
        self.remember=remember;self.turn=None;self.cars={};self.known_lanes=set();self.reinitializations=0

    def observe(self,view,reset=False):
        if reset or not self.remember:
            self.cars={};self.known_lanes=set();self.turn=None
        elapsed=0 if self.turn is None else view['turn']-self.turn
        if elapsed<0:raise ValueError('Observation order reversed')
        for car,states in self.cars.values():
            for _ in range(elapsed):states_copy={step_car(car,h,t) for h,t in states};states.clear();states.update(states_copy)
        visible=set(view['visible_lanes']);current={c['id'] for c in view['cars']}
        self.cars={k:v for k,v in self.cars.items() if v[0]['lane_y'] not in visible or k in current}
        for car in view['cars']:
            old=self.cars.get(car['id']);states=set()
            if old and all(old[0][key]==car[key] for key in ('lane_y','direction','cells_per_move','move_period_turns','length_cells')):
                states={(h,t) for h,t in old[1] if h==car['head_cell']}
                if not states:self.reinitializations+=1
            if not states:states={(car['head_cell'],t) for t in range(1,car['move_period_turns']+1)}
            self.cars[car['id']]=(car,states)
        self.known_lanes.update(visible);self.turn=view['turn']

    def forecast(self,horizon):
        states={k:(c,set(s)) for k,(c,s) in self.cars.items()};layers=[]
        for _ in range(horizon):
            blocked=set(range(1,9))-self.known_lanes
            for k,(c,s) in states.items():
                s={step_car(c,h,t) for h,t in s};states[k]=(c,s)
                sign=1 if c['direction']=='right' else -1
                if any(any(h-sign*i==0 for i in range(c['length_cells'])) for h,t in s):blocked.add(c['lane_y'])
            layers.append(blocked)
        return layers


def belief_plan(view,belief,horizon=24):
    """Robust no-collision search; unknown lanes conservatively blocked."""
    h=min(horizon,100-view['turn']);reachable={view['player_y']:''};best=''
    for blocked in belief.forecast(h):
        nxt={}
        for y,path in reachable.items():
            for a,d in [('U',1),('S',0),('D',-1)]:
                target=max(0,min(9,y+d))
                if target==9:return path+a
                if target not in blocked and target not in nxt:nxt[target]=path+a
        if not nxt:break
        best=nxt[max(nxt)];reachable=nxt
    return best or 'S'
