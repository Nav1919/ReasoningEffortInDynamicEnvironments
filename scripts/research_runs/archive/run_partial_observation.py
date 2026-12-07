"""Offline masked-observation feasibility pilot; no credentials or inference."""
import json,msvcrt
from run_adaptive_gpt import host,container

OUT=host.WORKSPACE/'outputs/freeway-partial-observation-20261206'


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    host.save(OUT/'protocol.json',dict(revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),
        seeds=list(range(4)),difficulties=['E','H'],radii=[None,2,1],policies=['memoryless','history'],horizon=24,
        max_turns=100,max_episodes=48,paid_calls=0,paid_cost_usd=0,heldout=False))
    code='''import json,time
from age_study.common import make_env,player_y,step_outcome
from freeway_partial_observation import project,Belief,belief_plan
from freeway_observation import decode
reports=[]
for difficulty in ('E','H'):
 for seed in range(4):
  for radius in (None,2,1):
   for remember in (False,True):
    env,actual=make_env(difficulty,seed);b=Belief(remember);trace=[];collisions=0;goal=False;reset=False;false_safe=0;coverage_failures=0;elapsed=0
    for _ in range(100):
     full=env.observe();view=project(full,radius);t=time.monotonic();b.observe(view,reset);p=belief_plan(view,b);elapsed+=time.monotonic()-t;a=p[0]
     # Evaluation-only: check every retained hypothesis against true state.
     # These diagnostics are not sent to the controller.
     actual_by_id={};counts={}
     for c in decode(full)['cars']:
      lane=c['lane_y'];idx=counts.get(lane,0);counts[lane]=idx+1;actual_by_id[f'{lane}:{idx}']=(c['head_cell'],c['turns_until_move'])
     coverage_failures+=sum(actual_by_id.get(k) not in states for k,(_,states) in b.cars.items())
     y=player_y(env);blocked=b.forecast(1)[0]
     for action,delta in [('U',1),('S',0),('D',-1)]:
      target=max(0,min(9,y+delta));predicted_safe=target==9 or target not in blocked
      false_safe+=int(predicted_safe and step_outcome(env,action)[1])
     _,done,score,hit=env.step(a);reset=bool(hit);collisions+=int(hit);goal=bool(done and a=='U' and y==8)
     trace.append(dict(view=view,action=a,plan=p,collision=bool(hit),y=player_y(env),score=score,known_lanes=len(b.known_lanes),
                      hypotheses=sum(len(v[1]) for v in b.cars.values()),ambiguous_cars=sum(len(v[1])>1 for v in b.cars.values())))
     if done:break
    reports.append(dict(difficulty=difficulty,seed=seed,actual_seed=actual,radius=radius,policy='history' if remember else 'memoryless',turns=len(trace),goal=goal,
                        collisions=collisions,y=player_y(env),score=score,forecast_false_safe=false_safe,belief_coverage_failures=coverage_failures,
                        reinitializations=b.reinitializations,planning_seconds=elapsed,trace=trace))
print(json.dumps(reports))'''
    result=container(code,timeout=240)
    host.save(OUT/'episodes.json',result)
    summary=[{k:v for k,v in r.items() if k!='trace'} for r in result];host.save(OUT/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
