"""Run local rubric routing on existing development evidence; no paid calls."""
import json
import msvcrt
import statistics
import subprocess
import time
from run_adaptive_gpt import container, host
from calibrated_gpt_router import features, deterministic, request

SOURCE=host.WORKSPACE/'outputs/adaptive-gpt-warm-expanded-20261206'
OUT=host.WORKSPACE/'outputs/calibrated-router-20261206'


def qwen(payload):
    return container('import json,sys,urllib.request; r=urllib.request.Request("http://hermes-model:11434/api/chat",data=sys.argv[1].encode(),headers={"Content-Type":"application/json"}); print(json.dumps(json.load(urllib.request.urlopen(r,timeout=70))))',json.dumps(payload),network=host.NETWORK)


def main():
    p=json.loads((SOURCE/'protocol.json').read_text())
    snaps=p['snapshots']
    assert len(snaps)==12 and all(s['seed'] in range(4) and s['split']=='train' for s in snaps)
    assert host.EXPECTED_MODEL[:12] in host.cmd('docker','exec','hermes-local-experiment-model','ollama','list')
    assert json.loads(host.cmd('docker','network','inspect',host.NETWORK))[0]['Internal']
    records=[json.loads((SOURCE/(s['id']+'.json')).read_text()) for s in snaps]
    # Prior measured development means are fixed before routing.
    latency={e:statistics.mean(r['policies'][i]['elapsed_seconds'] for r in records) for i,e in enumerate(('low','medium','high'))}
    fs=[features(s['observation'],s['age'],s['seconds_per_turn'],latency) for s in snaps]
    OUT.mkdir(parents=True,exist_ok=False)
    host.save(OUT/'protocol.json',dict(source=str(SOURCE),revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),
        latency=latency,features=fs,snapshot_ids=[s['id'] for s in snaps],requests=[request(f) for f in fs],
        max_router_calls=13,max_runtime_seconds=1200,paid_api_calls=0,interpretation='Calibration replay on previously observed development cases'))
    selected=[]
    started=time.monotonic()
    try:
        host.save(OUT/'warmup.json',qwen(dict(model='qwen3:8b',think=False,stream=False,keep_alive='20m',
            messages=[dict(role='user',content='Reply exactly ready')],options=dict(num_predict=8,num_ctx=16384))))
        for s,f in zip(snaps,fs):
            if time.monotonic()-started>1100: break
            t=time.monotonic();rule=deterministic(f);rule_seconds=time.monotonic()-t
            t=time.monotonic();response=None;error=None
            try: response=qwen(request(f))
            except Exception as exc: error=type(exc).__name__
            elapsed=time.monotonic()-t
            value=(response or {}).get('message',{}).get('content','').strip().lower()
            if value not in ('low','medium','high') or (response or {}).get('done_reason')!='stop':value=None
            row=dict(id=s['id'],deterministic=rule,deterministic_seconds=rule_seconds,qwen=value,qwen_seconds=elapsed,response=response,error=error)
            host.save(OUT/(s['id']+'.json'),row);selected.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='response'}),flush=True)
    finally:
        subprocess.run(['docker','exec','hermes-local-experiment-model','ollama','stop','qwen3:8b'],capture_output=True,timeout=30)
    scores=container('import sys,json; from calibrated_gpt_router import replay; s,r,c=json.load(sys.stdin); print(json.dumps([replay(a,b,d,d["qwen_seconds"]) for a,b,d in zip(s,r,c)]))',input_data=json.dumps([snaps,records,selected]),timeout=120)
    host.save(OUT/'scores.json',scores)


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()
