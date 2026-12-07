"""Fresh-state factorial memory/effort ablation, matched development cases."""
import json,msvcrt,os,random,time,urllib.request,urllib.error
import run_partial_gpt as prior
from run_partial_gpt import host,container,KEY,MODEL,N,NoRedirect,actor_request
from adaptive_gpt import _action
from gpt_effort_challenge import score

OUT=host.WORKSPACE/'outputs/partial-snapshot-study-20261206'
MAX_INPUT=10000


def main():
    prior.NAMES+=('partial-gpt-risk-20261206','partial-memory-ablation-20261206')
    receipts=prior.reconcile();reserved=sum(r['conservative_usd'] for r in receipts)
    a=json.loads((host.WORKSPACE/'outputs/freeway-partial-observation-20261206/episodes.json').read_text())
    b=json.loads((host.WORKSPACE/'outputs/partial-gpt-risk-20261206/risk-local.json').read_text())
    episodes=[dict(e,source='masked-'+e['policy']) for e in a if e['difficulty']=='H' and e['radius']==1]+[dict(e,source='risk') for e in b if e['difficulty']=='H']
    cases,counts=container('import json,sys; from partial_snapshot_study import build; print(json.dumps(build(json.load(sys.stdin))))',input_data=json.dumps(episodes),timeout=120)
    if not 0<len(cases)<=24:raise ValueError('Unexpected case count')
    schedule=[];rng=random.Random(20261206)
    for c in cases:
        arms=[(m,e) for m in ('memoryless','history') for e in ('low','medium')];rng.shuffle(arms)
        for memory,effort in arms:
            req=actor_request(c[memory],effort)
            if len(json.dumps(req).encode())+4096>MAX_INPUT:raise ValueError('Input cap')
            schedule.append(dict(id=c['id'],memory=memory,effort=effort,request=req))
    bound=len(schedule)*(MAX_INPUT*.5+N)/1e6
    if reserved+bound>2:raise ValueError('Aggregate cap exceeded')
    if host.cmd('git','-C',str(host.REPO),'status','--porcelain'):raise ValueError('Dirty checkout')
    OUT.mkdir(parents=True,exist_ok=False)
    host.save(OUT/'protocol.json',dict(cases=cases,candidate_counts=counts,schedule=schedule,model=MODEL,
        estimated_upper_bound_usd=bound,previous_conservative_usd=reserved,paid_cap_usd=2,max_runtime_seconds=1200,
        revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),
        scope='Development only; frozen 2x2 memory/effort factorial, identical fresh state within case. Excludes states with no safe action and identical memory inputs. Timing replay is separate, not live gameplay.'))
    host.save(OUT/'budget-reconciliation.json',dict(receipts=receipts,conservative_actual_usd=reserved))
    key=KEY.read_text(encoding='utf-8-sig').strip();opener=urllib.request.build_opener(NoRedirect())
    def api(path,payload=None):
        req=urllib.request.Request('https://api.openai.com/v1/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(req,timeout=60) as x:return json.load(x)
        except urllib.error.HTTPError as e:return dict(status='http_error',http_status=e.code)
    av=api('models/'+MODEL);host.save(OUT/'model-availability.json',av)
    if av.get('id')!=MODEL:raise ValueError('Actor unavailable')
    start=time.monotonic();byid={c['id']:c for c in cases};results=[]
    def journal(row):
        with (OUT/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
    for item in schedule:
        if time.monotonic()-start>1100:break
        journal(dict(event='started',id=item['id'],memory=item['memory'],effort=item['effort']))
        t=time.monotonic();response=None;error=None
        try:response=api('responses',item['request'])
        except Exception as e:error=type(e).__name__
        seconds=time.monotonic()-t;a=_action(response or {});case=byid[item['id']]
        row=dict(id=item['id'],seed=case['seed'],category=case['category'],memory=item['memory'],effort=item['effort'],action=a,elapsed_seconds=seconds,response=response,error=error,**score(case,a))
        results.append(row);journal(dict(event='result',record=row));print(json.dumps({k:v for k,v in row.items() if k!='response'}),flush=True)
        if error or (response or {}).get('status')=='http_error':break
    host.save(OUT/'results.json',results)
    code='''import json,sys
from age_study.common import make_env,player_y
from age_study.replay import evaluate
cases,rows=json.load(sys.stdin);out=[]
for c in cases:
 r=[x for x in rows if x['id']==c['id']]
 if len(r)!=4 or not all(x['valid'] for x in r):
  out.append(dict(id=c['id'],status='incomplete'));continue
 env,_=make_env('H',c['seed'],c['prefix'])
 for tick in (1,4):
  waits=[int(x['elapsed_seconds']/tick) for x in r];h=max(waits)+5
  out.append(dict(id=c['id'],tick=tick,status='scored',rows=[dict(memory=x['memory'],effort=x['effort'],wait=w,**evaluate(env,player_y(env),w,x['action'],h)) for x,w in zip(r,waits)]))
print(json.dumps(out))'''
    host.save(OUT/'timed-replay.json',container(code,input_data=json.dumps([cases,results]),timeout=120))
    host.save(OUT/'summary.json',dict(planned=len(schedule),attempted=len(results),elapsed_seconds=time.monotonic()-start))


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
