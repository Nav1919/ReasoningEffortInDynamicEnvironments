"""New development boards, paid GPT actors, local Qwen routing, matched replay."""
import json,msvcrt,os,random,statistics,time,subprocess,urllib.request,urllib.error
from run_adaptive_gpt import host,container,KEY,MODEL,N,NoRedirect
from run_calibrated_router import qwen
from adaptive_gpt import actor_request,_action
from retreat_router import features,rule,route_request
from gpt_effort_challenge import score

OUT=host.WORKSPACE/'outputs/retreat-router-validation-20261206'


def main():
    names=('adaptive-gpt-pilot-20261206','adaptive-gpt-warm-expanded-20261206','gpt-effort-challenge-20261206')
    prior=[json.loads((host.WORKSPACE/'outputs'/n/'protocol.json').read_text()) for n in names]
    used=[s for p in prior for s in p.get('snapshots',p.get('cases',[]))]
    keys=[[s['difficulty'],s['seed'],s['prefix']] for s in used]
    cases,counts=container('import json,sys; from gpt_effort_challenge import select; used={tuple(x) for x in json.loads(sys.argv[1])}; rows=[json.loads(x) for x in open("/code/age_study/data/snapshots.jsonl")]; print(json.dumps(select([x for x in rows if (x["difficulty"],x["seed"],x["prefix"]) not in used],per_category=6)))',json.dumps(keys),timeout=120)
    assert 0<len(cases)<=18
    old=json.loads((host.WORKSPACE/'outputs'/names[-1]/'results.json').read_text())
    latency={e:statistics.mean(x['elapsed_seconds'] for x in old if x['effort']==e and x['category']=='retreat') for e in ('low','medium','high')}
    rng=random.Random(57418)
    fs=[]
    for i,s in enumerate(cases):
        # Most cases have time for possible medium escalation, with a fast
        # or old-view control in every category. No labels enter features.
        s.update(age=2 if i%6==4 else 0,seconds_per_turn=1 if i%6==5 else 6)
        f=features(s['observation'],s['age'],s['seconds_per_turn'],latency);f['router_allowance_seconds']=.7;fs.append(f)
    bound=4*len(cases)*(max(len(json.dumps(actor_request(s,MODEL,'medium',N)).encode()) for s in cases)*.1+4096*.1+N*.5)/1e6
    if bound+sum(p['estimated_upper_bound_usd'] for p in prior)>2:raise ValueError('Aggregate cap exceeded')
    OUT.mkdir(parents=True,exist_ok=False)
    host.save(OUT/'protocol.json',dict(cases=cases,features=fs,requests=[route_request(f) for f in fs],candidate_counts=counts,
        model=MODEL,router_digest=host.EXPECTED_MODEL,latency=latency,estimated_upper_bound_usd=bound,paid_cap_usd=2,
        max_router_calls=len(cases)+1,max_gpt_calls=4*len(cases),max_runtime_seconds=1200,
        revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),interpretation='New development states, not independent held-out seeds; single-decision replay'))
    assert host.EXPECTED_MODEL[:12] in host.cmd('docker','exec','hermes-local-experiment-model','ollama','list')
    assert json.loads(host.cmd('docker','network','inspect',host.NETWORK))[0]['Internal']
    start=time.monotonic();routes=[];results=[]
    def journal(name,row):
        with (OUT/name).open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
    try:
        host.save(OUT/'warmup.json',qwen(dict(model='qwen3:8b',think=False,stream=False,keep_alive='20m',messages=[dict(role='user',content='Reply ready')],options=dict(num_predict=8,num_ctx=16384))))
        for s,f in zip(cases,fs):
            if time.monotonic()-start>1100:break
            t=time.monotonic();d=rule(f);dt=time.monotonic()-t
            t=time.monotonic();r=None;error=None
            try:r=qwen(route_request(f))
            except Exception as e:error=type(e).__name__
            elapsed=time.monotonic()-t;v=(r or {}).get('message',{}).get('content','').strip().lower()
            if v not in ('low','medium') or (r or {}).get('done_reason')!='stop':v=None
            route=dict(id=s['id'],deterministic=d,deterministic_seconds=dt,qwen=v,qwen_seconds=elapsed,response=r,error=error)
            routes.append(route);journal('routes.jsonl',route);print('route',s['id'],d,v,flush=True)
    finally:subprocess.run(['docker','exec','hermes-local-experiment-model','ollama','stop','qwen3:8b'],capture_output=True,timeout=30)
    host.save(OUT/'routes.json',routes)
    schedule=[]
    for s,r in zip(cases,routes):
        policies=['low','medium','high']+(['adaptive'] if r['qwen'] else []);rng.shuffle(policies)
        for p in policies:
            effort=r['qwen'] if p=='adaptive' else p
            schedule.append(dict(id=s['id'],policy=p,effort=effort,request=actor_request(s,MODEL,effort,N)))
    host.save(OUT/'schedule.json',schedule)
    key=KEY.read_text(encoding='utf-8-sig').strip();opener=urllib.request.build_opener(NoRedirect())
    def api(path,payload=None):
        req=urllib.request.Request('https://api.openai.com/v1/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(req,timeout=75) as x:return json.load(x)
        except urllib.error.HTTPError as e:return dict(status='http_error',http_status=e.code)
    avail=api('models/'+MODEL);host.save(OUT/'model-availability.json',avail)
    if avail.get('id')!=MODEL:raise ValueError('Actor unavailable')
    byid={s['id']:s for s in cases};byroute={r['id']:r for r in routes}
    for item in schedule:
        if time.monotonic()-start>1110:break
        journal('attempts.jsonl',dict(event='started',id=item['id'],policy=item['policy']))
        t=time.monotonic();r=None;error=None
        try:r=api('responses',item['request'])
        except Exception as e:error=type(e).__name__
        a=_action(r or {});elapsed=time.monotonic()-t;row=dict(id=item['id'],policy=item['policy'],effort=item['effort'],action=a,
            elapsed_seconds=elapsed+(byroute[item['id']]['qwen_seconds'] if item['policy']=='adaptive' else 0),response=r,error=error,**score(byid[item['id']],a))
        results.append(row);journal('attempts.jsonl',dict(event='result',record=row));print('actor',item['id'],item['policy'],a,row['safe'],flush=True)
        if error or (r or {}).get('status')=='http_error':break
    host.save(OUT/'results.json',results)
    code='''import json,sys
from age_study.common import make_env,player_y
from age_study.replay import evaluate
cases,routes,results=json.load(sys.stdin);out=[]
for s,r in zip(cases,routes):
    rows={x['policy']:x for x in results if x['id']==s['id']}
    if set(rows)!={'low','medium','high','adaptive'} or not all(x['valid'] for x in rows.values()):
        out.append(dict(id=s['id'],status='incomplete'));continue
    rows['deterministic']=dict(rows[r['deterministic']],policy='deterministic',elapsed_seconds=rows[r['deterministic']]['elapsed_seconds']+r['deterministic_seconds'])
    waits={k:s['age']+int(x['elapsed_seconds']/s['seconds_per_turn']) for k,x in rows.items()}; horizon=max(waits.values())+5
    env,_=make_env(s['difficulty'],s['seed'],s['prefix'])
    out.append(dict(id=s['id'],status='scored',rows=[dict(policy=k,effort=x['effort'],wait=waits[k],**evaluate(env,player_y(env),waits[k],x['action'],horizon)) for k,x in rows.items()]))
print(json.dumps(out))'''
    scores=container(code,input_data=json.dumps([cases,routes,results]),timeout=120);host.save(OUT/'scores.json',scores)
    host.save(OUT/'summary.json',dict(planned=len(schedule),attempted=len(results),elapsed_seconds=time.monotonic()-start))


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
