"""Owner-approved bounded closed-loop development comparison. Host-only API key."""
import ctypes,json,msvcrt,os,subprocess,time,urllib.request,urllib.error,sys
from run_adaptive_gpt import host,KEY,MODEL,N,NoRedirect
from run_calibrated_router import qwen
from adaptive_gpt import actor_request,_action
from retreat_router import features,route_request
from gpt_freshness_episode import wait_turns,should_refresh
from gpt_local_guard import guard
from observation_control import choose

OUT=host.WORKSPACE/'outputs/gpt-freshness-episodes-20261206'
TICK=1.0
MAX_CALLS=35
SEEDS=(0,1)
POLICIES=('low','adaptive','freshness')


def simulator(seed,difficulty='E'):
    return subprocess.Popen(['docker','run','--rm','-i','--network','none','--read-only','--user','10000:10000',
        '--cap-drop','ALL','--security-opt','no-new-privileges','--memory','2g','--cpus','4','--pids-limit','128',
        '--mount',f'type=bind,src={host.REPO},dst=/code,readonly',
        '--mount','type=volume,src=research-worker-home,dst=/reference,readonly,volume-subpath=research/freeway',
        '--env','PYTHONPATH=/code:/reference/source/src:/reference/site-packages','--env','PYTHONDONTWRITEBYTECODE=1',
        '--env','PYGAME_HIDE_SUPPORT_PROMPT=1','--env','SDL_VIDEODRIVER=dummy','--entrypoint','/usr/bin/python3.13',
        host.IMAGE,'-m','gpt_freshness_episode',str(seed),difficulty],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)


def main():
    global OUT,POLICIES,MAX_CALLS,SEEDS,TICK
    if sys.argv[1:]!=['--hard']:raise ValueError('Use --hard; previous pilots complete')
    OUT=host.WORKSPACE/'outputs/gpt-hard-speed-episodes-20261206'
    SEEDS=(2,3);MAX_CALLS=30
    POLICIES=('low','hybrid','local')
    names=('adaptive-gpt-pilot-20261206','adaptive-gpt-warm-expanded-20261206','gpt-effort-challenge-20261206','retreat-router-validation-20261206','gpt-freshness-episodes-20261206','gpt-hybrid-episodes-20261206')
    prior=[json.loads((host.WORKSPACE/'outputs'/n/'protocol.json').read_text()) for n in names]
    latency=prior[-1]['latency'];max_input=16000
    max_total=MAX_CALLS*len(SEEDS)*2*2
    bound=max_total*(max_input*.1+N*.5)/1e6
    if bound+sum(p['estimated_upper_bound_usd'] for p in prior)>2:raise ValueError('Budget exceeded')
    if host.cmd('git','-C',str(host.REPO),'status','--porcelain'):raise ValueError('Dirty research checkout')
    OUT.mkdir(parents=True,exist_ok=False)
    order=[(2,1,'local'),(2,1,'low'),(2,1,'hybrid'),(3,4,'local'),(3,4,'hybrid'),(3,4,'low'),
           (2,4,'local'),(2,4,'hybrid'),(2,4,'low'),(3,1,'local'),(3,1,'low'),(3,1,'hybrid')]
    host.save(OUT/'protocol.json',dict(order=order,seeds=SEEDS,policies=POLICIES,model=MODEL,router_digest=host.EXPECTED_MODEL,
        max_calls_per_episode=MAX_CALLS,max_actor_calls=max_total,max_turns_per_episode=100,max_runtime_seconds=1200,
        difficulty='H',seconds_per_turn=[1,4],age_refresh_threshold_turns=1,max_refreshes_per_decision=1,latency=latency,
        paid_cap_usd=2,estimated_upper_bound_usd=bound,max_input_bytes_plus_overhead=max_input,
        revision=host.cmd('git','-C',str(host.REPO),'rev-parse','HEAD'),
        clock='Logical measured-inference clock, floor per decision, S while waiting, action consumes a turn; no residual fractional clock; simulator control overhead excluded',
        invalid_action='Explicit S fallback counted as failure; invalid routing stops episode, no retry',
        hybrid='Low GPT, S while waiting; check proposal against current public-observation occupancy before applying. Override only unsafe or invalid proposals; no additional GPT requests.',
        local='Public-observation greedy control, no model inference. One action per logical turn.',
        interpretation='Two development seeds, bounded closed-loop episodes; may hit call cap before game terminal'))
    key=KEY.read_text(encoding='utf-8-sig').strip();opener=urllib.request.build_opener(NoRedirect())
    def api(path,payload=None):
        req=urllib.request.Request('https://api.openai.com/v1/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(req,timeout=60) as r:return json.load(r)
        except urllib.error.HTTPError as e:return dict(status='http_error',http_status=e.code)
    av=api('models/'+MODEL);host.save(OUT/'model-availability.json',av)
    if av.get('id')!=MODEL:raise ValueError('Actor unavailable')
    started=time.monotonic();all_calls=0;router_calls=0;fatal=False;summaries=[]
    def journal(file,row):
        with (OUT/file).open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for seed,TICK,policy in order:
            if fatal or time.monotonic()-started>1100:break
            filename=f'{seed}-{TICK}-{policy}.jsonl';calls=invalid=refreshes=stale_applied=overrides=0;refreshed=False;efforts={};inference_seconds=0;output_tokens=0;input_tokens=0;reasoning_tokens=0;guard_seconds=0
            proc=simulator(seed,'H');state=None;reason='unknown'
            try:
                state=json.loads(proc.stdout.readline());journal(filename,dict(event='initial',state=state))
                def advance(actions):
                    proc.stdin.write(json.dumps({'actions':actions})+'\n');proc.stdin.flush()
                    new=json.loads(proc.stdout.readline());journal(filename,dict(event='transition',state=new));return new
                while not state['terminal'] and calls<MAX_CALLS and time.monotonic()-started<1100:
                    snapshot=state['observation'];effort='low';route=None;route_seconds=0
                    if policy=='local':
                        t=time.monotonic();action=choose(snapshot);guard_seconds+=time.monotonic()-t
                        journal(filename,dict(event='local_action',action=action));state=advance(action);continue
                    if policy=='adaptive':
                        f=features(snapshot,0,TICK,latency);f['router_allowance_seconds']=.7
                        t=time.monotonic();router_calls+=1
                        try:route=qwen(route_request(f))
                        except Exception as e:journal(filename,dict(event='routing_error',type=type(e).__name__));reason='routing_error';break
                        route_seconds=time.monotonic()-t
                        effort=route.get('message',{}).get('content','').strip().lower()
                        journal(filename,dict(event='route',features=f,response=route,elapsed_seconds=route_seconds,effort=effort))
                        if effort not in ('low','medium') or route.get('done_reason')!='stop':reason='invalid_router';break
                    request=actor_request({'observation':snapshot},MODEL,effort,N)
                    if len(json.dumps(request).encode())+4096>max_input:raise ValueError('Input budget exceeded')
                    if all_calls>=max_total or time.monotonic()-started>1100:reason='budget';break
                    calls+=1;all_calls+=1;efforts[effort]=efforts.get(effort,0)+1
                    journal(filename,dict(event='actor_started',call=calls,request=request,observed_turn=state['turns']))
                    t=time.monotonic();response=None;error=None
                    try:response=api('responses',request)
                    except Exception as e:error=type(e).__name__
                    elapsed=time.monotonic()-t+route_seconds;inference_seconds+=elapsed
                    action=_action(response or {});usage=(response or {}).get('usage',{})
                    output_tokens+=usage.get('output_tokens',0);input_tokens+=usage.get('input_tokens',0);reasoning_tokens+=usage.get('output_tokens_details',{}).get('reasoning_tokens',0)
                    waits=wait_turns(elapsed,TICK)
                    journal(filename,dict(event='actor_result',response=response,error=error,action=action,elapsed_seconds=elapsed,waits=waits,effort=effort))
                    if error or (response or {}).get('status')=='http_error':fatal=True;reason='api_failure';break
                    if action is None:invalid+=1
                    if waits:state=advance('S'*min(waits,100-state['turns']))
                    if state['terminal']:break
                    if should_refresh(policy,waits,refreshed) and calls<MAX_CALLS:
                        refreshes+=1;refreshed=True;journal(filename,dict(event='refresh',discarded=action,age_turns=waits));continue
                    if policy=='hybrid':
                        t=time.monotonic();decision=guard(state['observation'],action);duration=time.monotonic()-t;guard_seconds+=duration
                        overrides+=int(decision['overridden']);journal(filename,dict(event='guard',proposed=action,observed_turn=state['turns'],elapsed_seconds=duration,**decision))
                        if not decision['overridden']:stale_applied+=int(waits>0)
                        state=advance(decision['action'])
                    else:
                        stale_applied+=int(waits>0);state=advance(action or 'S')
                    refreshed=False
                if state['terminal']:reason='goal' if state['goal'] else 'game_timeout'
                elif calls>=MAX_CALLS:reason='call_cap'
                elif reason=='unknown':reason='batch_deadline'
                summary=dict(seed=seed,seconds_per_turn=TICK,difficulty='H',policy=policy,termination=reason,calls=calls,invalid=invalid,refreshes=refreshes,stale_applied=stale_applied,overrides=overrides,guard_seconds=guard_seconds,efforts=efforts,
                    inference_seconds=inference_seconds,input_tokens=input_tokens,output_tokens=output_tokens,reasoning_tokens=reasoning_tokens,
                    **{k:state[k] for k in ('turns','collisions','goal','y','score','actual_seed')})
                host.save(OUT/f'{seed}-{TICK}-{policy}-summary.json',summary);summaries.append(summary);print(json.dumps(summary),flush=True)
            finally:
                if proc.poll() is None:
                    try:proc.stdin.write('{"close":true}\n');proc.stdin.flush();proc.wait(timeout=20)
                    except Exception:proc.kill();proc.wait()
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        host.save(OUT/'summary.json',dict(episodes=summaries,actor_calls=all_calls,router_calls=router_calls,elapsed_seconds=time.monotonic()-started,fatal=fatal))


if __name__=='__main__':
    with (host.STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);main()
