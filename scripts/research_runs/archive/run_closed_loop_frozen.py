"""One frozen supplementary closed-loop evaluation, no post-test tuning."""
import ctypes,hashlib,json,msvcrt,os,subprocess,time,urllib.request,urllib.error
import run_partial_gpt as prior
from run_partial_gpt import host,container,KEY,MODEL,N,NoRedirect,actor_request,router_request,qwen,summary_input
from adaptive_gpt import _action
from freeway_partial_observation import project,Belief
from clock_aware_partial_policy import public_features,select

OUT=host.WORKSPACE/'outputs/frozen-closed-loop-20261206';MAX_INPUT=10000;CAP=2.;SEEDS=(5,6)


def simulator(seed):
    return subprocess.Popen(['docker','run','--rm','-i','--network','none','--read-only','--user','10000:10000',
        '--cap-drop','ALL','--security-opt','no-new-privileges','--memory','2g','--cpus','4','--pids-limit','128',
        '--mount',f'type=bind,src={host.REPO},dst=/code,readonly',
        '--mount','type=volume,src=research-worker-home,dst=/reference,readonly,volume-subpath=research/freeway',
        '--env','PYTHONPATH=/code:/reference/source/src:/reference/site-packages','--env','PYTHONDONTWRITEBYTECODE=1',
        '--env','PYGAME_HIDE_SUPPORT_PROMPT=1','--env','SDL_VIDEODRIVER=dummy','--entrypoint','/usr/bin/python3.13',
        host.IMAGE,'-m','gpt_freshness_episode',str(seed),'H','--supplementary'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)


def main():
    prior.NAMES+=('partial-gpt-risk-20261206','partial-memory-ablation-20261206','partial-snapshot-study-20261206','clock-policy-validation-20261206','clock-policy-heldout-20261206')
    receipts=prior.reconcile();reserved=sum(r['conservative_usd'] for r in receipts);spent=0.;next_bound=(MAX_INPUT*.5+N)/1e6
    if reserved+next_bound>CAP:raise ValueError('No budget remaining')
    if host.cmd('git','-C',str(host.REPO),'status','--porcelain'):raise ValueError('Dirty checkout')
    source=host.WORKSPACE/'outputs/clock-policy-heldout-20261206/frozen-policy.json';frozen=json.loads(source.read_text());config=frozen['config']
    order=[(5,1,'history_medium'),(5,4,'clock_state'),(5,1,'qwen_gated'),(5,4,'history_medium'),(5,1,'clock_state'),(5,4,'qwen_gated'),
           (6,4,'qwen_gated'),(6,1,'clock_state'),(6,4,'history_medium'),(6,1,'qwen_gated'),(6,4,'clock_state'),(6,1,'history_medium')]
    OUT.mkdir(parents=True,exist_ok=False)
    host.save(OUT/'protocol.json',dict(order=order,seeds=SEEDS,difficulty='H',radius=1,clocks=[1,4],model=MODEL,router_digest=host.EXPECTED_MODEL,
        config=config,frozen_policy_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),
        max_turns=100,max_calls_per_episode=100,max_runtime_per_seed=1200,paid_cap_usd=CAP,prior_conservative_usd=reserved,
        max_input_bytes_plus_overhead=MAX_INPUT,max_output_tokens=N,max_next_request_cost_usd=next_bound,
        budget='Reserve conservative bound before every request; reconcile metered usage immediately, no retries; stop if unmapped or incomplete billing evidence.',
        scope='Supplementary closed-loop reuse of two prior test seeds, not a second independent held-out set. No tuning.'))
    host.save(OUT/'budget-reconciliation.json',dict(receipts=receipts,conservative_actual_usd=reserved))
    code='''import json
from age_study.common import make_env,player_y
from freeway_partial_observation import project,Belief,belief_plan
from freeway_risk_planner import choose
out=[]
for s in (5,6):
 for policy in ('robust','risk'):
  env,_=make_env('H',s);b=Belief(True);reset=False;trace=[];hits=0;goal=False
  for _ in range(100):
   view=project(env.observe(),1);b.observe(view,reset);a=belief_plan(view,b)[0] if policy=='robust' else choose(view,b)
   y=player_y(env);_,done,score,hit=env.step(a);reset=bool(hit);hits+=int(hit);goal=bool(done and a=='U' and y==8)
   trace.append(dict(view=view,action=a,collision=bool(hit),score=score))
   if done:break
  out.append(dict(seed=s,policy=policy,goal=goal,turns=len(trace),collisions=hits,score=score,trace=trace))
print(json.dumps(out))'''
    host.save(OUT/'local-baselines.json',container(code,timeout=120))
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
    reports=[];fatal=False;stop=None;started=time.monotonic();batch_start=None;last_seed=None;total_calls=0
    def journal(file,row):
        with (OUT/file).open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for seed,tick,policy in order:
            if fatal:break
            if seed!=last_seed:
                last_seed=seed;batch_start=time.monotonic()
                host.save(OUT/f'warmup-{seed}.json',qwen(dict(model='qwen3:8b',think=False,stream=False,keep_alive='20m',messages=[dict(role='user',content='Reply ready')],options=dict(num_predict=8,num_ctx=16384))))
            if time.monotonic()-batch_start>1100:stop='deadline';break
            if reserved+spent+next_bound>CAP:stop='budget';break
            proc=simulator(seed);history=Belief(True);calls=router_calls=invalid=0;elapsed_total=0.;efforts={};ins=outs=0;reason='unknown';filename=f'{seed}-{tick}-{policy}.jsonl'
            print('start',seed,tick,policy,flush=True)
            try:
                state=json.loads(proc.stdout.readline());journal(filename,dict(event='initial',state=state));history.observe(project(state['observation'],1))
                def advance(action):
                    proc.stdin.write(json.dumps(dict(actions=action))+'\n');proc.stdin.flush();s=json.loads(proc.stdout.readline());journal(filename,dict(event='transition',state=s))
                    if not s['terminal']:history.observe(project(s['observation'],1),reset=bool(s['applied'][-1]['collision']))
                    return s
                while not state['terminal'] and calls<100:
                    if time.monotonic()-batch_start>1100:stop='deadline';reason=stop;break
                    if reserved+spent+next_bound>CAP:stop='budget';reason=stop;break
                    view=project(state['observation'],1);info=summary_input(view,history);f=public_features(info)
                    memory,effort=('history','medium') if policy=='history_medium' else select(config,tick,f);route_seconds=0.
                    if policy=='qwen_gated' and tick==4 and f['complex']:
                        payload=router_request(info);payload['messages'][0]['content']+='\nPublic next-step risk estimates: '+json.dumps(f['risks'])+'. The timing-calibrated default is '+effort+'. Select low or medium only; answer exactly one of those words.'
                        t=time.monotonic();r=None;router_calls+=1
                        try:r=qwen(payload)
                        except Exception as e:journal(filename,dict(event='router_error',type=type(e).__name__));reason='router_error';break
                        route_seconds=time.monotonic()-t;v=r.get('message',{}).get('content','').strip().lower()
                        journal(filename,dict(event='route',request=payload,response=r,effort=v,seconds=route_seconds))
                        if v not in ('low','medium') or r.get('done_reason')!='stop':reason='invalid_router';break
                        effort=v
                    if memory=='memoryless':
                        b=Belief(False);b.observe(view);info=summary_input(view,b)
                    req=actor_request(info,effort)
                    if len(json.dumps(req).encode())+4096>MAX_INPUT:reason='input_bound';break
                    calls+=1;total_calls+=1;efforts[effort]=efforts.get(effort,0)+1
                    journal(filename,dict(event='actor_started',request=req,observed_turn=state['turns'],memory=memory,effort=effort,reserved_upper_usd=next_bound))
                    t=time.monotonic();response=None;error=None
                    try:response=api('responses',req)
                    except Exception as e:error=type(e).__name__
                    seconds=time.monotonic()-t+route_seconds;elapsed_total+=seconds;a=_action(response or {});usage=(response or {}).get('usage',{})
                    journal(filename,dict(event='actor_result',response=response,error=error,action=a,elapsed_seconds=seconds,memory=memory,effort=effort))
                    if error or (response or {}).get('status')=='http_error' or not usage or response.get('model')!=MODEL or response.get('service_tier')!='default':
                        spent+=next_bound;fatal=True;reason='billing_or_api_error';break
                    i,o=usage['input_tokens'],usage['output_tokens'];ins+=i;outs+=o;charge=(i*.5+o)/1e6;spent+=charge
                    if charge>next_bound or reserved+spent>CAP:fatal=True;reason='budget_anomaly';break
                    if a is None:invalid+=1;reason='invalid_action';break
                    for _ in range(min(int(seconds/tick),100-state['turns'])):
                        state=advance('S')
                        if state['terminal']:break
                    if not state['terminal']:state=advance(a)
                    if calls%20==0:print('progress',seed,tick,policy,calls,state['turns'],state['collisions'],flush=True)
                if state['terminal']:reason='goal' if state['goal'] else 'game_timeout'
                elif calls>=100:reason='call_cap'
                elif reason=='unknown':reason='deadline'
                row=dict(seed=seed,tick=tick,policy=policy,calls=calls,router_calls=router_calls,invalid=invalid,termination=reason,efforts=efforts,inference_seconds=elapsed_total,input_tokens=ins,output_tokens=outs,
                    **{k:state[k] for k in ('turns','collisions','goal','score','y')})
                host.save(OUT/(filename.replace('.jsonl','-summary.json')),row);reports.append(row);print(json.dumps(row),flush=True)
            finally:
                if proc.poll() is None:
                    try:proc.stdin.write('{"close":true}\n');proc.stdin.flush();proc.wait(timeout=20)
                    except Exception:proc.kill();proc.wait()
            if stop or fatal:break
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        subprocess.run(['docker','exec','hermes-local-experiment-model','ollama','stop','qwen3:8b'],capture_output=True,timeout=30)
        host.save(OUT/'summary.json',dict(episodes=reports,expected_conditions=len(order),actor_calls=total_calls,elapsed_seconds=time.monotonic()-started,fatal=fatal,stop=stop,
            conservative_new_cost_usd=spent,conservative_total_cost_usd=reserved+spent))


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
