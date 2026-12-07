"""Bounded fresh-observation development study, no local router calls."""
import json,msvcrt,os,random,time,urllib.request,urllib.error
from run_adaptive_gpt import host,container,KEY,MODEL,N,NoRedirect
from adaptive_gpt import actor_request,_action
from gpt_effort_challenge import score

OUT=host.WORKSPACE/'outputs/gpt-effort-challenge-20261206'


def main():
    prior=[host.WORKSPACE/'outputs'/n/'protocol.json' for n in ('adaptive-gpt-pilot-20261206','adaptive-gpt-warm-expanded-20261206')]
    p=[json.loads(x.read_text()) for x in prior]
    excluded=[s['id'] for s in p[1]['snapshots']]
    data=container('import json,sys; from gpt_effort_challenge import select; rows=[json.loads(x) for x in open("/code/age_study/data/snapshots.jsonl")]; print(json.dumps(select(rows,json.loads(sys.argv[1]))))',json.dumps(excluded),timeout=120)
    cases,counts=data
    if not cases or len(cases)>24:raise ValueError('Invalid case count')
    schedule=[]
    rng=random.Random(20261206)
    for case in cases:
        efforts=['low','medium','high'];rng.shuffle(efforts)
        for effort in efforts:schedule.append(dict(id=case['id'],effort=effort,request=actor_request(case,MODEL,effort,N)))
    bound=sum((len(json.dumps(r['request']).encode())+4096)*.1+N*.5 for r in schedule)/1e6
    if bound+sum(a['estimated_upper_bound_usd'] for a in p)>2:raise ValueError('Budget exceeded')
    OUT.mkdir(parents=True,exist_ok=False)
    host.save(OUT/'protocol.json',dict(cases=cases,candidate_counts=counts,schedule=schedule,estimated_upper_bound_usd=bound,
        revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),model=MODEL,paid_cap_usd=2,max_runtime_seconds=1200,
        authorization='Owner requested challenging-board study within existing budget',interpretation='Fresh-board diagnostic sample, not natural prevalence or held-out evidence'))
    key=KEY.read_text(encoding='utf-8-sig').strip();opener=urllib.request.build_opener(NoRedirect())
    def api(path,payload=None):
        r=urllib.request.Request('https://api.openai.com/v1/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(r,timeout=75) as x:return json.load(x)
        except urllib.error.HTTPError as e:return dict(status='http_error',http_status=e.code)
    availability=api('models/'+MODEL);host.save(OUT/'model-availability.json',availability)
    if availability.get('id')!=MODEL:raise ValueError('Model unavailable')
    by_id={c['id']:c for c in cases};results=[];start=time.monotonic()
    def journal(x):
        with (OUT/'attempts.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(x)+'\n');f.flush();os.fsync(f.fileno())
    for item in schedule:
        if time.monotonic()-start>1110:break
        journal(dict(event='started',id=item['id'],effort=item['effort']))
        t=time.monotonic();response=None;error=None
        try:response=api('responses',item['request'])
        except Exception as exc:error=type(exc).__name__
        action=_action(response or {});row=dict(id=item['id'],effort=item['effort'],category=by_id[item['id']]['category'],action=action,
            elapsed_seconds=time.monotonic()-t,response=response,error=error,**score(by_id[item['id']],action))
        journal(dict(event='result',record=row));results.append(row)
        print(json.dumps({k:v for k,v in row.items() if k!='response'}),flush=True)
        if error or (response or {}).get('status')=='http_error':break
    host.save(OUT/'results.json',results)
    host.save(OUT/'summary.json',dict(planned=len(schedule),attempted=len(results),elapsed_seconds=time.monotonic()-start))


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
