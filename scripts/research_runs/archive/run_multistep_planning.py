"""Bounded public-physics vs GPT six-move plan development comparison."""
import json,msvcrt,os,time,urllib.request,urllib.error
from run_adaptive_gpt import host,container,KEY,MODEL,N,NoRedirect
from run_freshness_episodes import simulator
from freeway_observation import prompt
from freeway_lookahead import plan

OUT=host.WORKSPACE/'outputs/gpt-multistep-planning-20261206'
MAX_CALLS=12;TICK=4;NSEEDS=(2,3);MAX_INPUT=16000


def parse(response):
    if response.get('status')!='completed':return None
    parts=[c['text'] for i in response.get('output',[]) if i.get('type')=='message' and i.get('role')=='assistant' for c in i.get('content',[]) if c.get('type')=='output_text']
    raw=''.join(parts).strip().upper()
    return raw if len(raw)==6 and all(a in 'UDS' for a in raw) else None


def request(observation):
    base=prompt(observation,TICK).replace('Return only U, D, or S.','')
    return dict(model=MODEL,input=base+'\nPlan the next SIX consecutive moves. The plan executes one move per future turn, starting after inference. Avoid entering lanes that trap you on subsequent updates. Output exactly six letters from U,D,S with no punctuation or spaces.',
                reasoning={'effort':'medium'},max_output_tokens=N,store=False)


def main():
    names=('adaptive-gpt-pilot-20261206','adaptive-gpt-warm-expanded-20261206','gpt-effort-challenge-20261206','retreat-router-validation-20261206','gpt-freshness-episodes-20261206','gpt-hybrid-episodes-20261206','gpt-hard-speed-episodes-20261206')
    prior=sum(json.loads((host.WORKSPACE/'outputs'/n/'protocol.json').read_text())['estimated_upper_bound_usd'] for n in names)
    bound=MAX_CALLS*len(NSEEDS)*(MAX_INPUT*.1+N*.5)/1e6
    if prior+bound>2:raise ValueError('Aggregate budget exceeded')
    OUT.mkdir(parents=True,exist_ok=False)
    host.save(OUT/'protocol.json',dict(model=MODEL,effort='medium',difficulty='H',seeds=NSEEDS,seconds_per_turn=TICK,
        plan_length=6,max_gpt_calls_per_episode=MAX_CALLS,max_gpt_calls=MAX_CALLS*len(NSEEDS),max_turns=100,
        estimated_upper_bound_usd=bound,prior_upper_bounds_usd=prior,paid_cap_usd=2,max_runtime_seconds=1200,
        revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),
        policy='Public current board only. S while waiting; execute literal plan one move per turn, discard remainder on collision/reset. Invalid plan stops episode.',
        local='Public traffic forecast and 24-turn layered search, receding-horizon; no model or private state.',
        scope='Development seeds; new plan prompt, no claim of controlled effort-only effect'))
    code='''from age_study.common import make_env,player_y,step_outcome
from freeway_lookahead import plan,forecast
import json,time
out=[]
for difficulty in ('E','H'):
 for seed in range(4):
  env,_=make_env(difficulty,seed);actions='';collisions=0;goal=False;elapsed=0;errors=0
  for _ in range(100):
   obs=env.observe();t=time.monotonic();p=plan(obs);elapsed+=time.monotonic()-t;a=p[0]
   y=player_y(env);b=forecast(obs,1)[0]
   for action,delta in [('U',1),('S',0),('D',-1)]:
    target=max(0,min(9,y+delta));errors+=int((target!=9 and target in b)!=step_outcome(env,action)[1])
   _,done,score,hit=env.step(a);actions+=a;collisions+=int(hit);goal=bool(done and a=='U' and y==8)
   if done:break
  out.append(dict(difficulty=difficulty,seed=seed,actions=actions,turns=len(actions),collisions=collisions,goal=goal,score=score,forecast_mismatches=errors,planning_seconds=elapsed))
print(json.dumps(out))'''
    local=container(code,timeout=120);host.save(OUT/'local-lookahead.json',local)
    if any(r['forecast_mismatches'] for r in local):raise ValueError('Public prediction mismatch')
    key=KEY.read_text(encoding='utf-8-sig').strip();opener=urllib.request.build_opener(NoRedirect())
    def api(path,payload=None):
        req=urllib.request.Request('https://api.openai.com/v1/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(req,timeout=75) as x:return json.load(x)
        except urllib.error.HTTPError as e:return dict(status='http_error',http_status=e.code)
    av=api('models/'+MODEL);host.save(OUT/'model-availability.json',av)
    if av.get('id')!=MODEL:raise ValueError('Model unavailable')
    start=time.monotonic();summaries=[];fatal=False
    for seed in NSEEDS:
        if fatal or time.monotonic()-start>1100:break
        proc=simulator(seed,'H');calls=0;elapsed=0;usage_in=usage_out=0;discarded=0;reason='unknown'
        def journal(data):
            with (OUT/f'{seed}-gpt-plan.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n');f.flush();os.fsync(f.fileno())
        try:
            state=json.loads(proc.stdout.readline());journal(dict(event='initial',state=state))
            def advance(a):
                proc.stdin.write(json.dumps(dict(actions=a))+'\n');proc.stdin.flush();s=json.loads(proc.stdout.readline());journal(dict(event='transition',state=s));return s
            while not state['terminal'] and calls<MAX_CALLS and time.monotonic()-start<1100:
                req=request(state['observation'])
                if len(json.dumps(req).encode())+4096>MAX_INPUT:raise ValueError('Input bound exceeded')
                calls+=1;journal(dict(event='started',request=req,turn=state['turns']))
                t=time.monotonic();response=None;error=None
                try:response=api('responses',req)
                except Exception as e:error=type(e).__name__
                seconds=time.monotonic()-t;elapsed+=seconds;actions=parse(response or {});usage=(response or {}).get('usage',{});usage_in+=usage.get('input_tokens',0);usage_out+=usage.get('output_tokens',0)
                journal(dict(event='response',response=response,error=error,plan=actions,elapsed_seconds=seconds))
                if error or (response or {}).get('status')=='http_error':fatal=True;reason='api_error';break
                waits=int(seconds/TICK)
                if waits:state=advance('S'*min(waits,100-state['turns']))
                if state['terminal']:break
                if not actions:reason='invalid_plan';break
                for i,a in enumerate(actions):
                    state=advance(a)
                    if state['terminal'] or state['applied'][-1]['collision']:
                        discarded+=len(actions)-i-1;break
            if state['terminal']:reason='goal' if state['goal'] else 'game_timeout'
            elif calls==MAX_CALLS:reason='call_cap'
            elif reason=='unknown':reason='deadline'
            summary=dict(seed=seed,termination=reason,calls=calls,inference_seconds=elapsed,input_tokens=usage_in,output_tokens=usage_out,discarded_plan_actions=discarded,
                **{k:state[k] for k in ('turns','collisions','goal','score','y')})
            host.save(OUT/f'{seed}-summary.json',summary);summaries.append(summary);print(json.dumps(summary),flush=True)
        finally:
            if proc.poll() is None:
                try:proc.stdin.write('{"close":true}\n');proc.stdin.flush();proc.wait(timeout=20)
                except Exception:proc.kill();proc.wait()
    host.save(OUT/'summary.json',dict(episodes=summaries,local_crossings=sum(r['goal'] for r in local),elapsed_seconds=time.monotonic()-start))


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
