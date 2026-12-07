"""Bounded partial-observation comparison; explicit conservative cost reconciliation."""
import ctypes,json,msvcrt,os,time,subprocess,urllib.request,urllib.error,sys
from run_adaptive_gpt import host,container,KEY,MODEL,N,NoRedirect
from run_freshness_episodes import simulator
from run_calibrated_router import qwen
from adaptive_gpt import _action
from freeway_partial_observation import project,Belief
from freeway_risk_planner import public_summary

OUT=host.WORKSPACE/'outputs/partial-gpt-risk-20261206'
TICK=4;MAX_CALLS=35;MAX_INPUT=10000
NAMES=('adaptive-gpt-pilot-20261206','adaptive-gpt-warm-expanded-20261206','gpt-effort-challenge-20261206','retreat-router-validation-20261206','gpt-freshness-episodes-20261206','gpt-hybrid-episodes-20261206','gpt-hard-speed-episodes-20261206','gpt-multistep-planning-20261206')


def reconcile():
    rows=[];ids=set()
    for name in NAMES:
        starts=0;responses=[]
        for f in (host.WORKSPACE/'outputs'/name).glob('*.jsonl'):
            for x in map(json.loads,f.open()):
                if x.get('event') in ('api_attempt_started','actor_started','started'):starts+=1
                if x.get('event') in ('result','actor_result','response'):
                    r=x.get('record',x).get('response') or {}
                    if r.get('model')==MODEL:responses.append(r)
        if starts!=len(responses) or not starts:raise ValueError('Unreconciled request in '+name)
        for r in responses:
            if r['id'] in ids or r.get('service_tier')!='default':raise ValueError('Unexpected billing evidence')
            ids.add(r['id'])
        a=sum(r['usage']['input_tokens'] for r in responses);b=sum(r['usage']['output_tokens'] for r in responses)
        # Twice the highest standard cache-write rate and output rate; no
        # cache discounts assumed; allowance covers regional premium too.
        rows.append(dict(run=name,requests=starts,input_tokens=a,output_tokens=b,conservative_usd=(a*.5+b*1)/1e6))
    return rows


def summary_input(view,belief):
    # Omit duplicated car rows; the belief includes current and remembered cars.
    s=public_summary(view,belief)
    s['current']={k:v for k,v in s['current'].items() if k!='cars'}
    return json.dumps(s,separators=(',',':'),sort_keys=True)


def actor_request(info,effort):
    text=('Play Freeway with partial observations. Player y=0 start, 9 goal, x=0. U advances, D retreats, S stays. '
          'Visible lanes are within one lane; unknown lanes are absent. Each remembered car has direction, length, speed, period and possible (head cell, turns until move) pairs inferred only from past observations. '
          'One move: move player first; goal wins immediately. Traffic heads outside -4..4 wrap to the opposite edge without further movement. '
          'Otherwise decrement countdown; at zero advance head by signed cells_per_move and reset countdown to period. Body extends length-1 cells behind head. '
          'Collision if destination lane contains cell zero after update; collision resets player and traffic. Avoid traps several turns ahead, but make progress. '
          'You have incomplete information, so use the hypotheses and uncertainty. Reply exactly U, D or S.\n'+info)
    return dict(model=MODEL,input=text,reasoning={'effort':effort},max_output_tokens=N,store=False)


def router_request(info):
    return dict(model='qwen3:8b',think=False,stream=False,keep_alive='20m',options=dict(seed=7,temperature=.6,top_p=.95,num_predict=16,num_ctx=16384),
        messages=[dict(role='user',content=('Choose GPT effort LOW or MEDIUM for Freeway with limited visibility. One turn is four seconds. '
          'Use LOW for straightforward movement; MEDIUM if ambiguous nearby car phases or blocked escape options warrant extra planning and the expected delay is acceptable. '
          'Do not choose the game action. Reply exactly low or medium.\n'+info))])


def main():
    resume=sys.argv[1:]==['--resume']
    prior=reconcile();reserved=sum(r['conservative_usd'] for r in prior);bound=4*MAX_CALLS*(MAX_INPUT*.5+N)/1e6
    if reserved+bound>2:raise ValueError('Aggregate cap exceeded')
    if host.cmd('git','-C',str(host.REPO),'status','--porcelain'):raise ValueError('Dirty checkout')
    if resume:
        if (OUT/'summary-resumed.json').exists() or (OUT/'resume-receipt.json').exists():raise ValueError('Resume already attempted')
        original=(OUT/'0-fixed-low.jsonl');events=[json.loads(x) for x in original.open()];state=events[-1]['state']
        if not state['terminal'] or not state['goal']:raise ValueError('First episode is not verified terminal')
        if any((OUT/f'{s}-{p}.jsonl').exists() for s,p in [(0,'qwen-adaptive'),(1,'qwen-adaptive'),(1,'fixed-low')]):raise ValueError('Unexpected existing attempts')
        results=[r for r in events if r['event']=='actor_result']
        recovered=dict(seed=0,policy='fixed-low',calls=len(results),invalid=sum(r['action'] is None for r in results),termination='goal',efforts={'low':len(results)},
            inference_seconds=sum(r['elapsed_seconds'] for r in results),input_tokens=sum(r['response']['usage']['input_tokens'] for r in results),
            output_tokens=sum(r['response']['usage']['output_tokens'] for r in results),**{k:state[k] for k in ('turns','collisions','goal','score','y')})
        host.save(OUT/'0-fixed-low-summary.json',recovered)
        host.save(OUT/'resume-receipt.json',dict(recovered=recovered,reason='Terminal observation lacks state; no further projection needed after game ends.',remaining=[(0,'qwen-adaptive'),(1,'qwen-adaptive'),(1,'fixed-low')]))
    else:
        OUT.mkdir(parents=True,exist_ok=False)
    if not resume:
        host.save(OUT/'budget-reconciliation.json',dict(previous_upper_bound_usd=1.9888645,verified_requests=sum(r['requests'] for r in prior),
        receipts=prior,conservative_actual_usd=reserved,price_source='https://developers.openai.com/api/docs/pricing',
        method='All input priced at $0.50/M and output at $1/M; 2x maximum standard cache-write/output rates; no cache discounts; includes incomplete responses. This is an estimate, not an invoice.'))
        host.save(OUT/'protocol.json',dict(seeds=[0,1],difficulty='H',radius=1,seconds_per_turn=TICK,max_calls_per_episode=MAX_CALLS,
        max_actor_calls=4*MAX_CALLS,model=MODEL,router='qwen3:8b',router_digest=host.EXPECTED_MODEL,
        policy=['fixed-low','qwen-adaptive'],paid_cap_usd=2,previous_conservative_usd=reserved,estimated_upper_bound_usd=bound,
        max_input_bytes_plus_overhead=MAX_INPUT,max_runtime_seconds=1200,horizon=12,unknown_prior=.25,
        revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),interpretation='Two previously failed hard development seeds; identical public belief summary, one action per call, no hidden state sent to either model.'))
    code='''import json
from age_study.common import make_env,player_y
from freeway_partial_observation import project,Belief
from freeway_risk_planner import choose
out=[]
for difficulty in ('E','H'):
 for seed in range(4):
  env,_=make_env(difficulty,seed);b=Belief(True);reset=False;trace=[];hits=0;goal=False
  for _ in range(100):
   view=project(env.observe(),1);b.observe(view,reset);a=choose(view,b);y=player_y(env);_,done,score,hit=env.step(a);reset=bool(hit);hits+=int(hit);goal=bool(done and a=='U' and y==8)
   trace.append(dict(view=view,action=a,collision=bool(hit),score=score))
   if done:break
  out.append(dict(difficulty=difficulty,seed=seed,goal=goal,turns=len(trace),collisions=hits,score=score,trace=trace))
print(json.dumps(out))'''
    if not resume:host.save(OUT/'risk-local.json',container(code,timeout=120))
    assert host.EXPECTED_MODEL[:12] in host.cmd('docker','exec','hermes-local-experiment-model','ollama','list')
    assert json.loads(host.cmd('docker','network','inspect',host.NETWORK))[0]['Internal']
    key=KEY.read_text(encoding='utf-8-sig').strip();opener=urllib.request.build_opener(NoRedirect())
    def api(path,payload=None):
        req=urllib.request.Request('https://api.openai.com/v1/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(req,timeout=60) as x:return json.load(x)
        except urllib.error.HTTPError as e:return dict(status='http_error',http_status=e.code)
    av=api('models/'+MODEL);host.save(OUT/('model-availability-resumed.json' if resume else 'model-availability.json'),av)
    if av.get('id')!=MODEL:raise ValueError('Actor unavailable')
    start=time.monotonic();fatal=False;reports=[recovered] if resume else []
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        host.save(OUT/('warmup-resumed.json' if resume else 'warmup.json'),qwen(dict(model='qwen3:8b',think=False,stream=False,keep_alive='20m',messages=[dict(role='user',content='Reply ready')],options=dict(num_predict=8,num_ctx=16384))))
        order=[(0,'fixed-low'),(0,'qwen-adaptive'),(1,'qwen-adaptive'),(1,'fixed-low')]
        for seed,policy in order[1:] if resume else order:
            if fatal or time.monotonic()-start>1100:break
            proc=simulator(seed,'H');b=Belief(True);calls=invalid=0;elapsed_total=0;efforts={};ins=outs=0;reason='unknown'
            def journal(row):
                with (OUT/f'{seed}-{policy}.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
            try:
                state=json.loads(proc.stdout.readline());journal(dict(event='initial',state=state));view=project(state['observation'],1);b.observe(view)
                def advance(action):
                    proc.stdin.write(json.dumps(dict(actions=action))+'\n');proc.stdin.flush();s=json.loads(proc.stdout.readline());journal(dict(event='transition',state=s))
                    if not s['terminal']:b.observe(project(s['observation'],1),reset=bool(s['applied'][-1]['collision']))
                    return s
                while not state['terminal'] and calls<MAX_CALLS and time.monotonic()-start<1100:
                    view=project(state['observation'],1);info=summary_input(view,b);effort='low';route_seconds=0
                    if policy=='qwen-adaptive':
                        t=time.monotonic();r=None
                        try:r=qwen(router_request(info))
                        except Exception as e:journal(dict(event='router_error',type=type(e).__name__));reason='router_error';break
                        route_seconds=time.monotonic()-t;effort=r.get('message',{}).get('content','').strip().lower()
                        journal(dict(event='route',request=router_request(info),response=r,effort=effort,seconds=route_seconds))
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
                row=dict(seed=seed,policy=policy,calls=calls,invalid=invalid,termination=reason,efforts=efforts,inference_seconds=elapsed_total,input_tokens=ins,output_tokens=outs,
                    **{k:state[k] for k in ('turns','collisions','goal','score','y')})
                host.save(OUT/f'{seed}-{policy}-summary.json',row);reports.append(row);print(json.dumps(row),flush=True)
            finally:
                if proc.poll() is None:
                    try:proc.stdin.write('{"close":true}\n');proc.stdin.flush();proc.wait(timeout=20)
                    except Exception:proc.kill();proc.wait()
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        subprocess.run(['docker','exec','hermes-local-experiment-model','ollama','stop','qwen3:8b'],capture_output=True,timeout=30)
        host.save(OUT/('summary-resumed.json' if resume else 'summary.json'),dict(episodes=reports,elapsed_seconds=time.monotonic()-start,fatal=fatal))


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
