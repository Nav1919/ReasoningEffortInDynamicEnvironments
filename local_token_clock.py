"""Collect an owner-approved frozen local actor pilot and score its token clock.

Exact approved requests, no retries/rescue calls, no performance filtering.
Outputs stay separate from historical age-study data. The common continuation
is simulator-reference scoring, not an online LLM policy. Tests:
python -m unittest test_local_token_clock -v (synthetic responses only).
"""
import argparse,copy,hashlib,json,pathlib,time
from integrated_freeway import RecordedOllama,require_gpu,save,utc
from paired_comparison import unique_object

SOURCE_PATHS=('age_study/common.py','age_study/replay.py',
    'decision_model_experiments/reasoning_actor_agent.py','decision_model_experiments/actor_agent.py',
    'decision_model_experiments/experiment_runner.py')


def validate_proposal(p,source_root):
    from age_study.common import RATES,AGES,HORIZON_AFTER_ACTION,SPLITS,make_env,build_prompt,plain
    if p['kind']!='review_only_local_token_clock_pilot' or p['execution_authorized'] is not False:
        raise ValueError('Original review proposal required; approval is a separate receipt')
    if p['heldout_execution'] is not False or p['policy_training'] is not False or p['unmeasured_interruption_conditions']!=[]:
        raise ValueError('Development full-mode collection only')
    if (p['tokens_per_world_turn']!=list(RATES) or p['observation_ages_turns']!=list(AGES)
            or p['continuation_horizon_after_latest_action']!=HORIZON_AFTER_ACTION
            or p['splits']!={key:list(v) for key,v in SPLITS.items()}):raise ValueError('Approved clock/split controls drifted')
    if set(p['sources'])!=set(SOURCE_PATHS):raise ValueError('Incomplete prompt/evaluator sources')
    for name,expected in p['sources'].items():
        if hashlib.sha256((pathlib.Path(source_root)/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Approved source drift: '+name)
    budget=p['budget']
    if budget!={'max_runtime_seconds':1200,'request_timeout_seconds':180,
        'max_model_calls_including_warmup':5,'paid_model_api_cap_usd':0,'automatic_retries':0}:
        raise ValueError('Approved resource controls drifted')
    expected_order=[(2,'quick'),(2,'deliberate'),(3,'quick'),(3,'deliberate')]
    if [(r['seed'],r['mode']) for r in p['requests']]!=expected_order:raise ValueError('Approved request order drifted')
    for row in p['requests']:
        if row['prefix']!='UUU':raise ValueError('Snapshot setup differs')
        env,actual=make_env('E',row['seed'],row['prefix']);obs=env.observe()
        if row['real_seed']!=actual or row['snapshot']!=plain(obs):raise ValueError('Frozen snapshot differs')
        expected={'model':p['frozen_model']['name'],'think':row['mode']=='deliberate','stream':False,
            'keep_alive':'5m','messages':[{'role':'user','content':build_prompt(obs,row['mode']=='deliberate')}],
            'options':{'seed':7,'temperature':0.6,'top_p':0.95,'num_predict':8192,'num_ctx':16384}}
        if json.dumps(row['request'],sort_keys=True)!=json.dumps(expected,sort_keys=True):
            raise ValueError('Approved literal actor request differs')
    return p


def score_calls(p,calls):
    from age_study.common import RATES,AGES,HORIZON_AFTER_ACTION,make_env,player_y,delay_turns
    from age_study.replay import evaluate
    rows=[];snapshots=[]
    for seed in (2,3):
        pair={c['mode']:c for c in calls if c['seed']==seed}
        complete=all(pair.get(m,{}).get('status')=='completed' for m in ('quick','deliberate'))
        env,_=make_env('E',seed,'UUU');y0=player_y(env)
        snapshot={'seed':seed,'prefix':'UUU','paired_valid_calls':complete,'paused_control':None}
        if complete:
            snapshot['paused_control']={m:evaluate(env,y0,0,pair[m]['action'],1+HORIZON_AFTER_ACTION)
                for m in ('quick','deliberate')}
        for rate in RATES:
            for age in AGES:
                if complete:
                    delays={m:delay_turns(pair[m]['output_tokens'],rate) for m in pair}
                    horizon=age+max(delays.values())+1+HORIZON_AFTER_ACTION
                else:delays={};horizon=None
                for mode in ('quick','deliberate'):
                    row={'seed':seed,'prefix':'UUU','mode':mode,'tokens_per_world_turn':rate,
                        'observation_age_turns':age,'status':'scored' if complete else 'unscored',
                        'common_horizon_turns':horizon,'call_status':pair.get(mode,{}).get('status','missing')}
                    if complete:
                        row.update(action=pair[mode]['action'],output_tokens=pair[mode]['output_tokens'],
                            inference_delay_turns=delays[mode],
                            **evaluate(env,y0,age+delays[mode],pair[mode]['action'],horizon))
                    else:row['reason']='Pair contains a missing, failed, invalid or unmetered call; no substituted action'
                    rows.append(row)
        snapshots.append(snapshot)
    return {'kind':'local_token_clock_counterfactual','rows':rows,'snapshots':snapshots,
        'statistical_units':2,'correlated_counterfactual_conditions':12,
        'completed_pairs':sum(s['paired_valid_calls'] for s in snapshots),
        'continuation':'Existing common simulator-reference greedy-safe continuation; not LLM policy performance',
        'interruption_conditions':[]}


def collect_calls(p,client,output):
    from age_study.common import parse_action
    calls=[]
    for index,row in enumerate(p['requests']):
        record={'index':index,'seed':row['seed'],'real_seed':row['real_seed'],'prefix':row['prefix'],
            'mode':row['mode'],'status':'missing','action':None,'output_tokens':None,'elapsed_seconds':None}
        if client.failed:
            record['error']='Not attempted after prior transport/deadline failure'
        else:
            started=time.monotonic();response=None;error=None
            try:response=client.post('chat',copy.deepcopy(row['request']))
            except Exception as exc:
                error=type(exc).__name__+': '+str(exc);client.failed=True
            record.update(elapsed_seconds=time.monotonic()-started,response=response,error=error)
            if error:record['status']='failed'
            else:
                action=parse_action(response.get('message',{}).get('content')) if response.get('done_reason')=='stop' else None
                tokens=response.get('eval_count')
                record.update(action=action,output_tokens=tokens,prompt_tokens=response.get('prompt_eval_count'))
                if action is None:record.update(status='invalid',error='Incomplete or invalid actor answer; no fallback/rescue')
                elif type(tokens) is not int or tokens<=0:record.update(status='unmetered',error='Missing measured generation tokens')
                else:record['status']='completed'
        save(output/f'call-{index}-{row["seed"]}-{row["mode"]}.json',record)
        calls.append(record)
    save(output/'calls.json',calls)
    return calls


def run(proposal_path,approval_path,installation_path,output):
    root=pathlib.Path(__file__).resolve().parent;output=pathlib.Path(output)
    if list(output.iterdir()):raise ValueError('Existing attempt output; automatic inference replay refused')
    raw=pathlib.Path(proposal_path).read_bytes();p=json.loads(raw,object_pairs_hook=unique_object)
    approval=json.loads(pathlib.Path(approval_path).read_text(),object_pairs_hook=unique_object)
    installation=json.loads(pathlib.Path(installation_path).read_text(),object_pairs_hook=unique_object)
    checksum=hashlib.sha256(raw).hexdigest()
    if approval.get('approved') is not True or approval.get('proposal_sha256')!=checksum:
        raise ValueError('Owner approval does not match the immutable proposal')
    if installation['proposal_sha256']!=checksum:raise ValueError('Installation proposal mismatch')
    validate_proposal(p,root)
    save(output/'proposal.json',p);save(output/'approval.json',approval);save(output/'installation.json',installation)
    save(output/'freeze.json',{'proposal_file_sha256':checksum,'utc':utc()})
    (output/'sources').mkdir()
    for role,ref in installation['sources'].items():
        data=(pathlib.Path('/sources')/role).read_bytes()
        if hashlib.sha256(data).hexdigest()!=ref['sha256']:raise ValueError('Source archive mismatch')
        (output/'sources'/role).write_bytes(data)
    budget=p['budget']
    client_protocol={'manifests':[{'frozen_model':p['frozen_model']}],
        'required_accelerator':'nvidia-gpu','limits':{'batch_seconds':budget['max_runtime_seconds'],
            'request_seconds':budget['request_timeout_seconds'],'max_requests':budget['max_model_calls_including_warmup']}}
    client=RecordedOllama('http://hermes-model:11434',client_protocol,output)
    try:
        save(output/'runtime-before.json',client.inventory())
        warm={'model':p['frozen_model']['name'],'messages':[{'role':'user','content':'Return only S.'}],
            'think':False,'stream':False,'keep_alive':'5m','options':{**p['requests'][0]['request']['options'],'num_predict':8}}
        response=client.post('chat',warm);save(output/'warmup.json',{'request':warm,'response':response})
        from run_model_freeway import parse_action
        if parse_action(response)!='S':raise ValueError('Invalid warmup; no retry')
        gpu=client.request('ps');save(output/'gpu-after-warmup.json',gpu);require_gpu(client_protocol,gpu)
        calls=collect_calls(p,client,output)
        scores=score_calls(p,calls);save(output/'scored.json',scores)
        runtime_after=True
        try:
            save(output/'runtime-after.json',client.inventory())
            gpu_after=client.request('ps');save(output/'gpu-after.json',gpu_after);require_gpu(client_protocol,gpu_after)
        except Exception as exc:
            runtime_after=False;save(output/'runtime-after-error.json',{'error':type(exc).__name__+': '+str(exc)})
        result={'status':'review','proposal_sha256':checksum,'planned_calls':4,
            'call_status_counts':{s:sum(c['status']==s for c in calls) for s in ('completed','invalid','unmetered','failed','missing')},
            'completed_pairs':scores['completed_pairs'],'scored_rows':sum(r['status']=='scored' for r in scores['rows']),
            'statistical_units':2,'runtime_after_verified':runtime_after,'generation_attempts_started':client.calls,
            'heldout_executed':False,'paid_model_api_used':False,'automatic_retries':0,
            'limitation':'Two development snapshots; correlated counterfactual rows and common reference continuation, not full-policy or held-out results.'}
        save(output/'result.json',result);return result
    except Exception as exc:
        if not (output/'calls.json').exists():
            client.failed=True
            missing=collect_calls(p,client,output)
            save(output/'scored.json',score_calls(p,missing))
        save(output/'failure.json',{'utc':utc(),'error':type(exc).__name__+': '+str(exc),
            'proposal_sha256':checksum,'generation_attempts_started':client.calls,'automatic_retry':False})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('proposal');parser.add_argument('approval');
    parser.add_argument('installation');parser.add_argument('output');args=parser.parse_args()
    print(json.dumps(run(args.proposal,args.approval,args.installation,args.output)))
