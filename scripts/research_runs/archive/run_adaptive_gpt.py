"""One owner-authorized $2 development pilot. Credentials stay on the host."""
import ctypes
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import urllib.error

import run as host

REPO = host.REPO
OUT = host.WORKSPACE / 'outputs/adaptive-gpt-pilot-20261206'
KEY = Path(os.environ.get('OPENAI_API_KEY_FILE', 'UNCONFIGURED_API_KEY_FILE'))
MODEL = 'gpt-6-luna'
CAP = 2.0
N = 2048
sys.path.insert(0, str(REPO))
from adaptive_gpt import collect_case, actor_request, router_request


def container(code, *args, network='none', timeout=90, input_data=None):
    command = ['docker', 'run', '--rm', '--network', network, '--read-only',
               '--user', '10000:10000', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
               '--memory', '2g', '--cpus', '4', '--pids-limit', '128',
               '--mount', f'type=bind,src={REPO},dst=/code,readonly',
               '--mount', 'type=volume,src=research-worker-home,dst=/reference,readonly,volume-subpath=research/freeway',
               '--env', 'PYTHONPATH=/code:/reference/source/src:/reference/site-packages',
               '--env', 'PYTHONDONTWRITEBYTECODE=1', '--env', 'PYGAME_HIDE_SUPPORT_PROMPT=1',
               '--env', 'SDL_VIDEODRIVER=dummy', '--entrypoint', '/usr/bin/python3.13',
               host.IMAGE, '-c', code, *args]
    if input_data is not None:
        command.insert(2, '-i')
    return json.loads(subprocess.check_output(command, timeout=timeout, text=True, input=input_data))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    global OUT
    expanded = sys.argv[1:] == ['--warm-expanded']
    if not expanded:
        raise ValueError('Use --warm-expanded; the original pilot is complete')
    OUT = host.WORKSPACE / 'outputs/adaptive-gpt-warm-expanded-20261206'
    limit = 48
    if host.cmd('git','-C',str(REPO),'status','--porcelain'):
        raise ValueError('Research checkout must be clean')
    if not json.loads(host.cmd('docker','network','inspect',host.NETWORK))[0]['Internal']:
        raise ValueError('Local model network is not isolated')
    if host.EXPECTED_MODEL[:12] not in host.cmd('docker','exec','hermes-local-experiment-model','ollama','list'):
        raise ValueError('Router weights changed')
    if host.cmd('docker','image','inspect','--format','{{.Id}}',host.IMAGE) != 'sha256:4d6347e8ee170d12fc564469c02985b79d1a89d5c34e21a561ccda34d216712b':
        raise ValueError('Runner image changed')
    snaps = container('''from age_study.common import make_env,plain,player_y
import json
data=[json.loads(x) for x in open('/code/age_study/data/snapshots.jsonl')]
out=[]
for seed in range(4):
    for index,y in enumerate((0,4,7)):
        difficulty='E' if (seed+index)%2==0 else 'H'
        candidates=[x for x in data if x['split']=='train' and x['seed']==seed and x['difficulty']==difficulty and x['y']<=y]
        row=max(candidates,key=lambda x:x['y'])
        env,_=make_env(difficulty,seed,row['prefix'])
        assert player_y(env)==row['y']
        out.append(dict(id=row['id'],seed=seed,split='train',difficulty=difficulty,prefix=row['prefix'],observation=plain(env.observe()),age=(seed+index)%2*2,seconds_per_turn=(1,2,4)[(seed+index)%3]))
print(json.dumps(out))''')
    protocol = dict(model=MODEL, router_digest=host.EXPECTED_MODEL, actor_max_output_tokens=N,
                    seeds=list(range(4)), snapshots=snaps, max_api_calls=limit, max_router_calls=13,
                    max_runtime_seconds=1200, paid_cap_usd=CAP,
                    revision=host.cmd('git','-C',str(REPO),'rev-parse','HEAD'),
                    authorization='Owner approved expanded warm-router evaluation; aggregate $2 ceiling retained',
                    requests=[dict(router=router_request(s,s['age'],s['seconds_per_turn']), actor=[actor_request(s,MODEL,e,N) for e in ('low','medium','high')]) for s in snaps])
    # Conservative fully uncached price bound (USD/MTok), including a generous
    # input overhead allowance. All calls have bounded output, no tools or retries.
    max_input = max(len(json.dumps(a).encode())+4096 for s in protocol['requests'] for a in s['actor'])
    bound = limit * (max_input*0.1 + N*0.5)/1_000_000
    prior_bound = json.loads((host.WORKSPACE/'outputs/adaptive-gpt-pilot-20261206/protocol.json').read_text())['estimated_upper_bound_usd']
    if bound + prior_bound > CAP:
        raise ValueError('Estimated upper bound exceeds cap')
    protocol.update(estimated_upper_bound_usd=bound, max_input_bytes_plus_overhead=max_input,
                    input_price_per_million=0.1, output_price_per_million=0.5)
    OUT.mkdir(parents=True, exist_ok=False)
    host.save(OUT/'protocol.json',protocol)
    key = KEY.read_text(encoding='utf-8-sig').strip()
    if not key.startswith('sk-'):
        raise ValueError('Invalid key format')
    opener = urllib.request.build_opener(NoRedirect())
    def api(path, payload=None, timeout=75):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request('https://api.openai.com/v1/'+path, data=data,
                                    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(req,timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            return {'status':'http_error','http_status':exc.code}
    availability = api('models/'+MODEL,timeout=20)
    host.save(OUT/'model-availability.json',availability)
    if availability.get('id') != MODEL:
        raise ValueError('Proposed API model unavailable; no inference requested')
    start = time.monotonic()
    calls = 0
    fatal = False
    results = []
    def journal(value):
        with (OUT/'attempts.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(value,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    def gpt(request):
        nonlocal calls, fatal
        if fatal or calls >= limit or time.monotonic()-start > 1110:
            raise ValueError('Stop condition reached')
        calls += 1
        journal(dict(event='api_attempt_started',number=calls,request=request))
        try:
            response = api('responses',request)
        except Exception:
            fatal = True
            raise
        if response.get('status') == 'http_error':
            fatal = True
        return response
    def qwen(request):
        if time.monotonic()-start > 1110:
            raise ValueError('Deadline reached')
        request = dict(request, keep_alive='20m')
        return container('import json,sys,urllib.request; r=urllib.request.Request("http://hermes-model:11434/api/chat",data=sys.argv[1].encode(),headers={"Content-Type":"application/json"}); print(json.dumps(json.load(urllib.request.urlopen(r, timeout=70))))',json.dumps(request),network=host.NETWORK)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        warmup = qwen({'model':'qwen3:8b','think':False,'stream':False,'messages':[{'role':'user','content':'Reply exactly: ready'}],'options':{'num_predict':8,'num_ctx':16384}})
        host.save(OUT/'warmup.json',warmup)
        if warmup.get('done') is not True:
            raise ValueError('Router warmup failed')
        for snap in snaps:
            if fatal or time.monotonic()-start > 1110:
                break
            result = collect_case(snap,model=MODEL,max_output_tokens=N,age=snap['age'],seconds_per_turn=snap['seconds_per_turn'],qwen=qwen,gpt=gpt,
                                  record_attempt=lambda label,record:journal(dict(event='result',snapshot_id=snap['id'],label=label,record=record)))
            host.save(OUT/(snap['id']+'.json'),result)
            results.append(result)
            print(json.dumps({'case':snap['id'],'policies':result['policies']}),flush=True)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        subprocess.run(['docker','exec','hermes-local-experiment-model','ollama','stop','qwen3:8b'],capture_output=True,timeout=30)
        host.save(OUT/'collection-summary.json',dict(api_attempts=calls,completed_cases=len(results),elapsed_seconds=time.monotonic()-start,fatal=fatal))
    scores = container('import json,sys; from adaptive_gpt import score_case; p=json.load(sys.stdin); print(json.dumps([score_case(s,r) for s,r in zip(p[0],p[1])]))',input_data=json.dumps([snaps,results]),timeout=120)
    host.save(OUT/'scores.json',scores)


if __name__ == '__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()
