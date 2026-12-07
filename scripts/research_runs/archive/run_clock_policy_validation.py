"""Frozen development calibration, isolated seed-4 validation, paired actor replay."""
import json,msvcrt,os,random,time,subprocess,urllib.request,urllib.error,sys,hashlib
import run_partial_gpt as prior
from run_partial_gpt import host,container,KEY,MODEL,N,NoRedirect,actor_request,qwen
from adaptive_gpt import _action
from gpt_effort_challenge import score
from clock_aware_partial_policy import calibrate,public_features,select,ARMS

OUT=host.WORKSPACE/'outputs/clock-policy-validation-20261206';MAX_INPUT=10000


def main():
    global OUT
    if sys.argv[1:]!=['--heldout']:raise ValueError('Validation completed; use --heldout for frozen final comparison')
    OUT=host.WORKSPACE/'outputs/clock-policy-heldout-20261206'
    prior.NAMES+=('partial-gpt-risk-20261206','partial-memory-ablation-20261206','partial-snapshot-study-20261206','clock-policy-validation-20261206')
    receipts=prior.reconcile();reserved=sum(r['conservative_usd'] for r in receipts)
    if reserved+144*(MAX_INPUT*.5+N)/1e6>2:raise ValueError('Aggregate cap exceeded')
    if host.cmd('git','-C',str(host.REPO),'status','--porcelain'):raise ValueError('Dirty checkout')
    frozen=host.WORKSPACE/'outputs/clock-policy-validation-20261206/frozen-policy.json'
    config=json.loads(frozen.read_text())['config']
    OUT.mkdir(parents=True,exist_ok=False)
    # This file is written before any held-out simulator query.
    host.save(OUT/'frozen-policy.json',dict(config=config,validation_policy_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),validation_seed=4,heldout_seeds=[5,6,7],
        qwen_rule='Only slow complex cases invoke Qwen. Its effort choice overrides the calibrated effort; memory choice remains calibrated. No routing call on fast/simple cases.',
        revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),model=MODEL,max_actor_calls=144,max_router_calls=36,
        selection='12 trajectories per seed, deterministic RNG 100*seed+i, physical state deduplication, up to 4 per category per seed',
        acceptance='Report every result, no refitting, no retry, no additional held-out collection; 1s and 4s clocks.'))
    code='''import json,random
from age_study.common import make_env
from freeway_partial_observation import project,Belief,belief_plan
from freeway_risk_planner import choose
from partial_snapshot_study import build
all_cases=[];counts={}
for seed in (5,6,7):
 eps=[]
 for i in range(12):
  env,_=make_env('H',seed);b=Belief(True);reset=False;trace=[];rng=random.Random(100*seed+i)
  for _ in range(100):
   view=project(env.observe(),1);b.observe(view,reset)
   if i==0:a=belief_plan(view,b)[0]
   elif i==1:a=choose(view,b)
   else:a=rng.choice('UDS') if rng.random()<.35 else choose(view,b)
   _,done,score,hit=env.step(a);reset=bool(hit);trace.append(dict(view=view,action=a,collision=reset,score=score))
   if done:break
  eps.append(dict(seed=seed,difficulty='H',source=f'test-trajectory-{i}',trace=trace))
 cases,c=build(eps,per_category=4,heldout=True);all_cases.extend(cases);counts[str(seed)]=c
print(json.dumps([all_cases,counts]))'''
    cases,counts=container(code,timeout=120)
    if not 0<len(cases)<=36 or {c['seed'] for c in cases}!={5,6,7}:raise ValueError('Invalid held-out selection')
    schedule=[];rng=random.Random(5672026)
    for c in cases:
        arms=list(ARMS);rng.shuffle(arms)
        for m,e in arms:
            payload=actor_request(c[m],e)
            if len(json.dumps(payload).encode())+4096>MAX_INPUT:raise ValueError('Input bound')
            schedule.append(dict(id=c['id'],memory=m,effort=e,request=payload))
    bound=len(schedule)*(MAX_INPUT*.5+N)/1e6
    host.save(OUT/'protocol.json',dict(cases=cases,candidate_counts=counts,schedule=schedule,model=MODEL,
        validation_seed=4,heldout_seeds=[5,6,7],estimated_upper_bound_usd=bound,previous_conservative_usd=reserved,
        paid_cap_usd=2,max_runtime_seconds=1200,design='Four fixed arms, frozen clock-only and clock+state selectors, measured local Qwen routing. Replay reuses fixed actor replies; not independent gameplay.'))
    host.save(OUT/'budget-reconciliation.json',dict(receipts=receipts,conservative_actual_usd=reserved))
    assert host.EXPECTED_MODEL[:12] in host.cmd('docker','exec','hermes-local-experiment-model','ollama','list')
    assert json.loads(host.cmd('docker','network','inspect',host.NETWORK))[0]['Internal']
    start=time.monotonic();routes=[]
    def journal(name,row):
        with (OUT/name).open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
    try:
        host.save(OUT/'warmup.json',qwen(dict(model='qwen3:8b',think=False,stream=False,keep_alive='20m',messages=[dict(role='user',content='Reply ready')],options=dict(num_predict=8,num_ctx=16384))))
        for c in cases:
            f=public_features(c['history'])
            for tick in (1,4):
                m,e=select(config,tick,f);route=dict(id=c['id'],tick=tick,features=f,clock_only=config['clock_only'][str(tick)],deterministic=[m,e],qwen=[m,e],router_seconds=0,invoked=False)
                if tick==4 and f['complex']:
                    payload=prior.router_request(c['history']);payload['messages'][0]['content']+='\nPublic next-step risk estimates: '+json.dumps(f['risks'])+'. The timing-calibrated default is '+e+'. Select low or medium only; answer exactly one of those words.'
                    t=time.monotonic();response=None;error=None
                    try:response=qwen(payload)
                    except Exception as ex:error=type(ex).__name__
                    elapsed=time.monotonic()-t;v=(response or {}).get('message',{}).get('content','').strip().lower()
                    if v not in ('low','medium') or (response or {}).get('done_reason')!='stop':v=None
                    route.update(qwen=[m,v] if v else None,router_seconds=elapsed,invoked=True,request=payload,response=response,error=error)
                routes.append(route);journal('routes.jsonl',route)
            print('routed',c['id'],routes[-1]['qwen'],flush=True)
    finally:subprocess.run(['docker','exec','hermes-local-experiment-model','ollama','stop','qwen3:8b'],capture_output=True,timeout=30)
    host.save(OUT/'routes.json',routes)
    key=KEY.read_text(encoding='utf-8-sig').strip();opener=urllib.request.build_opener(NoRedirect())
    def api(path,payload=None):
        req=urllib.request.Request('https://api.openai.com/v1/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(req,timeout=60) as x:return json.load(x)
        except urllib.error.HTTPError as e:return dict(status='http_error',http_status=e.code)
    av=api('models/'+MODEL);host.save(OUT/'model-availability.json',av)
    if av.get('id')!=MODEL:raise ValueError('Actor unavailable')
    byid={c['id']:c for c in cases};results=[]
    for item in schedule:
        if time.monotonic()-start>1100:break
        journal('attempts.jsonl',dict(event='started',id=item['id'],memory=item['memory'],effort=item['effort']))
        t=time.monotonic();response=None;error=None
        try:response=api('responses',item['request'])
        except Exception as x:error=type(x).__name__
        a=_action(response or {});c=byid[item['id']];row=dict(id=item['id'],seed=c['seed'],memory=item['memory'],effort=item['effort'],category=c['category'],action=a,elapsed_seconds=time.monotonic()-t,response=response,error=error,**score(c,a))
        results.append(row);journal('attempts.jsonl',dict(event='result',record=row));print('actor',row['id'],row['memory'],row['effort'],row['action'],row['safe'],flush=True)
        if error or (response or {}).get('status')=='http_error':break
    host.save(OUT/'results.json',results)
    code='''import json,sys
from age_study.common import make_env,player_y
from age_study.replay import evaluate
cases,routes,results=json.load(sys.stdin);out=[]
for c in cases:
 fixed={(r['memory'],r['effort']):r for r in results if r['id']==c['id']}
 if len(fixed)!=4 or not all(r['valid'] for r in fixed.values()):out.append(dict(id=c['id'],status='incomplete'));continue
 env,_=make_env('H',c['seed'],c['prefix'])
 for route in [r for r in routes if r['id']==c['id']]:
  tick=route['tick'];cand={':'.join(k):(r,0) for k,r in fixed.items()}
  cand['clock_only']=(fixed[tuple(route['clock_only'])],0);cand['clock_state']=(fixed[tuple(route['deterministic'])],0)
  if route['qwen']:cand['qwen_gated']=(fixed[tuple(route['qwen'])],route['router_seconds'])
  wait={k:int((r['elapsed_seconds']+extra)/tick) for k,(r,extra) in cand.items()};h=max(wait.values())+5
  out.append(dict(id=c['id'],seed=c['seed'],tick=tick,status='scored',rows=[dict(policy=k,memory=r['memory'],effort=r['effort'],safe=r['safe'],wait=wait[k],elapsed=r['elapsed_seconds']+extra,**evaluate(env,player_y(env),wait[k],r['action'],h)) for k,(r,extra) in cand.items()]))
print(json.dumps(out))'''
    host.save(OUT/'timed-replay.json',container(code,input_data=json.dumps([cases,routes,results]),timeout=120))
    host.save(OUT/'summary.json',dict(planned=len(schedule),attempted=len(results),elapsed_seconds=time.monotonic()-start))


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
