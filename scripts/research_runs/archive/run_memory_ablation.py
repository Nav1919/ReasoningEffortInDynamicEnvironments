"""Fixed-low memory ablation and selective Qwen router on hard dev seeds."""
import ctypes,json,msvcrt,os,time,subprocess,urllib.request,urllib.error
import run_partial_gpt as prior
from run_partial_gpt import host,KEY,MODEL,N,NoRedirect,simulator,qwen,summary_input,actor_request
from adaptive_gpt import _action
from freeway_partial_observation import project,Belief
from selective_partial_router import routing_gate

OUT=host.WORKSPACE/'outputs/partial-memory-ablation-20261206'
TICK=4;MAX_CALLS=30;MAX_INPUT=10000


def route_request(info,gate):
    payload=prior.router_request(info)
    payload['messages'][0]['content']+='\nA public-observation gate invoked you because candidate risk is uncertain or constrained. Estimated next-step collision risks (approximate, not ground truth): '+json.dumps(gate['risks'])+'. Choose medium if a more careful choice is likely worth its delay. Otherwise low.'
    return payload


def main():
    prior.NAMES+=('partial-gpt-risk-20261206',)
    receipts=prior.reconcile();reserved=sum(r['conservative_usd'] for r in receipts);bound=6*MAX_CALLS*(MAX_INPUT*.5+N)/1e6
    if reserved+bound>2:raise ValueError('Aggregate cap exceeded')
    if host.cmd('git','-C',str(host.REPO),'status','--porcelain'):raise ValueError('Dirty checkout')
    order=[(2,'memoryless'),(2,'history'),(2,'selective'),(3,'selective'),(3,'history'),(3,'memoryless')]
    OUT.mkdir(parents=True,exist_ok=False)
    host.save(OUT/'protocol.json',dict(order=order,seeds=[2,3],difficulty='H',radius=1,seconds_per_turn=TICK,max_calls_per_episode=MAX_CALLS,
        max_actor_calls=6*MAX_CALLS,model=MODEL,router='qwen3:8b',router_digest=host.EXPECTED_MODEL,
        paid_cap_usd=2,previous_conservative_usd=reserved,estimated_upper_bound_usd=bound,max_input_bytes_plus_overhead=MAX_INPUT,
        max_runtime_seconds=1200,revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),
        gate='Invoke Qwen only if a public next-step risk is fractional, or U and S both risky, and 2.3s actor + .7s router budget fits the 4s turn.',
        interpretation='Same actor prompt and native low effort for memory ablation, identical observation projection; selective arm uses history plus gate and measured Qwen overhead.'))
    host.save(OUT/'budget-reconciliation.json',dict(receipts=receipts,conservative_actual_usd=reserved,method='All input at $0.50/M and output at $1/M, twice max standard rates; includes incomplete requests.'))
    assert host.EXPECTED_MODEL[:12] in host.cmd('docker','exec','hermes-local-experiment-model','ollama','list')
    assert json.loads(host.cmd('docker','network','inspect',host.NETWORK))[0]['Internal']
    key=KEY.read_text(encoding='utf-8-sig').strip();opener=urllib.request.build_opener(NoRedirect())
    def api(path,payload=None):
        req=urllib.request.Request('https://api.openai.com/v1/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(req,timeout=60) as x:return json.load(x)
        except urllib.error.HTTPError as e:return dict(status='http_error',http_status=e.code)
    av=api('models/'+MODEL);host.save(OUT/'model-availability.json',av)
    if av.get('id')!=MODEL:raise ValueError('Actor unavailable')
    start=time.monotonic();fatal=False;reports=[]
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        host.save(OUT/'warmup.json',qwen(dict(model='qwen3:8b',think=False,stream=False,keep_alive='20m',messages=[dict(role='user',content='Reply ready')],options=dict(num_predict=8,num_ctx=16384))))
        for seed,policy in order:
            if fatal or time.monotonic()-start>1100:break
            proc=simulator(seed,'H');b=Belief(policy!='memoryless');calls=invalid=routes=0;elapsed_total=0;efforts={};ins=outs=0;reason='unknown'
            def journal(row):
                with (OUT/f'{seed}-{policy}.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
            try:
                state=json.loads(proc.stdout.readline());journal(dict(event='initial',state=state));b.observe(project(state['observation'],1))
                def advance(action):
                    proc.stdin.write(json.dumps(dict(actions=action))+'\n');proc.stdin.flush();s=json.loads(proc.stdout.readline());journal(dict(event='transition',state=s))
                    if not s['terminal']:b.observe(project(s['observation'],1),reset=bool(s['applied'][-1]['collision']))
                    return s
                while not state['terminal'] and calls<MAX_CALLS and time.monotonic()-start<1100:
                    view=project(state['observation'],1);info=summary_input(view,b);effort='low';route_seconds=0
                    if policy=='selective':
                        t=time.monotonic();gate=routing_gate(view,b);route_seconds=time.monotonic()-t;journal(dict(event='gate',gate=gate))
                        if gate['invoke']:
                            t=time.monotonic();r=None;routes+=1;request=route_request(info,gate)
                            try:r=qwen(request)
                            except Exception as e:journal(dict(event='router_error',type=type(e).__name__));reason='router_error';break
                            route_seconds+=time.monotonic()-t;effort=r.get('message',{}).get('content','').strip().lower()
                            journal(dict(event='route',request=request,response=r,effort=effort,seconds=route_seconds))
                            if effort not in ('low','medium') or r.get('done_reason')!='stop':reason='invalid_router';break
                    req=actor_request(info,effort)
                    if len(json.dumps(req).encode())+4096>MAX_INPUT:reason='input_bound';break
                    calls+=1;efforts[effort]=efforts.get(effort,0)+1;journal(dict(event='actor_started',request=req,observed_turn=state['turns']))
                    t=time.monotonic();response=None;error=None
                    try:response=api('responses',req)
                    except Exception as e:error=type(e).__name__
                    seconds=time.monotonic()-t+route_seconds;elapsed_total+=seconds;a=_action(response or {})
                    usage=(response or {}).get('usage',{});ins+=usage.get('input_tokens',0);outs+=usage.get('output_tokens',0)
                    journal(dict(event='actor_result',response=response,error=error,action=a,elapsed_seconds=seconds,effort=effort))
                    if error or (response or {}).get('status')=='http_error':fatal=True;reason='api_error';break
                    if a is None:invalid+=1;reason='invalid_action';break
                    for _ in range(min(int(seconds/TICK),100-state['turns'])):
                        state=advance('S')
                        if state['terminal']:break
                    if not state['terminal']:state=advance(a)
                if state['terminal']:reason='goal' if state['goal'] else 'game_timeout'
                elif calls==MAX_CALLS:reason='call_cap'
                elif reason=='unknown':reason='deadline'
                row=dict(seed=seed,policy=policy,calls=calls,router_calls=routes,invalid=invalid,termination=reason,efforts=efforts,inference_seconds=elapsed_total,input_tokens=ins,output_tokens=outs,
                    **{k:state[k] for k in ('turns','collisions','goal','score','y')})
                host.save(OUT/f'{seed}-{policy}-summary.json',row);reports.append(row);print(json.dumps(row),flush=True)
            finally:
                if proc.poll() is None:
                    try:proc.stdin.write('{"close":true}\n');proc.stdin.flush();proc.wait(timeout=20)
                    except Exception:proc.kill();proc.wait()
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        subprocess.run(['docker','exec','hermes-local-experiment-model','ollama','stop','qwen3:8b'],capture_output=True,timeout=30)
        host.save(OUT/'summary.json',dict(episodes=reports,elapsed_seconds=time.monotonic()-start,fatal=fatal))


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
