"""Frozen development protocol -> existing live runner -> replay/audit/comparison.

No scientific defaults are selected on import. The CLI requires a complete
protocol with immutable model identity, source hashes, split and resource limits.
This is a development integration path, not approval of a held-out evaluation.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import urllib.request
import uuid

from experiment_manifest import validate_comparison
from observation_history import ObservationHistory
import routing_rules
from paired_comparison import analyze, unique_object
from evaluation_audit import config_digest, audit


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


def save(path, value):
    """Exclusive artifacts; earlier attempts are never overwritten."""
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def validate_protocol(protocol):
    if protocol.get('kind') != 'development' or protocol.get('schema_version') != 1:
        raise ValueError('Only development protocols are supported; held-out execution is disabled')
    plans = protocol['manifests']
    validate_comparison(plans)
    if {m['active_mode'] for m in plans} != {'quick', 'deliberate'}:
        raise ValueError('A matched batch must include both declared modes')
    reference = plans[0]
    reserved = set(protocol['reserved_seeds'])
    if reserved != set(reference['seeds']['held_out']) or reserved & set(protocol['run_seeds']):
        raise ValueError('Reserved starts cannot be run')
    if not set(protocol['run_seeds']) <= set(reference['seeds']['development']):
        raise ValueError('Run seeds must belong to development')
    expected = {(seed, mode) for seed in protocol['run_seeds'] for mode in ('quick', 'deliberate')}
    order = [tuple(cell) for cell in protocol['order']]
    if len(order) != len(expected) or set(order) != expected:
        raise ValueError('Ordered batch must contain each planned development cell exactly once')
    budget = protocol['limits']
    gpu = protocol.get('required_accelerator') == 'nvidia-gpu'
    for name, low, high in [('batch_seconds', 1, 1200), ('request_seconds', 1, 180),
                            ('max_requests', 1, 512 if gpu else 128), ('max_steps', 1, 100)]:
        if type(budget[name]) is not int or not low <= budget[name] <= high:
            raise ValueError('Invalid resource limit: ' + name)
    if protocol['spending_cap_usd'] != 0 or protocol['held_out_authorized'] is not False:
        raise ValueError('Only zero-inference-charge development is authorized')
    model_digest = reference['frozen_model']['revision']
    if not re.fullmatch('[0-9a-f]{64}', model_digest.removeprefix('sha256:')):
        raise ValueError('A full served-model digest is required')
    common = reference['common_settings']
    contract=common.get('response_contract','single_action')
    if contract not in ('single_action','assess_then_act_v1'):raise ValueError('Unknown response contract')
    if contract!='single_action' and common['prompt'] not in ('source_grounded','source_grounded_local'):raise ValueError('Decision table requires grounded observations')
    if reference['environment'] != {'name': 'Freeway-v0', 'difficulty': {'variant': 'native-default'}}:
        raise ValueError('This adapter supports only the unmodified Freeway-v0 environment')
    pressure = reference['pressure']
    if (pressure['control'] != 'tick_seconds' or pressure['units'] != 'seconds'
            or type(pressure['value']) not in (int, float)
            or not math.isfinite(pressure['value']) or not 0.05 <= pressure['value'] <= 5):
        raise ValueError('Explicit bounded wall-clock tick_seconds required')
    if common['prompt'] not in ('original', 'progress', 'progress_source', 'source_grounded', 'source_grounded_local') or common['board'] not in ('full', 'structured'):
        raise ValueError('Unsupported prompt or board')
    if common['history_delay_turns'] < 0 or type(common['history_delay_turns']) is not int:
        raise ValueError('Invalid history delay')
    if common['routing']['policy'] not in ('fixed', 'difficulty_only', 'world_speed', 'freshness_aware'):
        raise ValueError('Unknown routing policy')
    options = common['model_options']
    if set(options) != {'num_predict', 'num_ctx', 'seed', 'temperature', 'top_p'}:
        raise ValueError('Exactly the declared sampling and resource options are required')
    for key, low, high in [('temperature', 0, 2), ('top_p', 0.001, 1)]:
        if type(options[key]) not in (int, float) or not math.isfinite(options[key]) or not low <= options[key] <= high:
            raise ValueError('Invalid sampling option: ' + key)
    for key in ('num_predict', 'num_ctx', 'seed'):
        if type(options[key]) is not int:
            raise ValueError('Explicit integer model option required: ' + key)
    if protocol.get('required_accelerator') not in (None, 'nvidia-gpu'):
        raise ValueError('Unsupported accelerator requirement')
    token_limit, context_limit = (8192, 16384) if gpu else (2048, 4096)
    if not 1 <= options['num_predict'] <= token_limit or not 256 <= options['num_ctx'] <= context_limit:
        raise ValueError('Model options exceed declared accelerator limits')
    for mode in ('quick', 'deliberate'):
        if reference['modes'][mode] != {'think': mode == 'deliberate'}:
            raise ValueError('Both modes differ only in the native thinking flag')
    checks=protocol.get('static_checks',[])
    if not isinstance(checks,list) or len(checks)>3:raise ValueError('At most three explicit development checks')
    for check in checks:
        if (not isinstance(check,dict) or set(check)!={'seed','prefix'}
                or type(check['seed']) is not int or check['seed'] not in reference['seeds']['development']
                or not isinstance(check['prefix'],str) or len(check['prefix'])>20
                or any(a not in 'UDS' for a in check['prefix'])):
            raise ValueError('Static checks require development seeds and bounded explicit setup actions')
    if checks and common['prompt'] not in ('source_grounded','source_grounded_local'):raise ValueError('Static gate requires the grounded observation interface')
    return protocol


class RecordedOllama:
    """Single-flight local calls with durable started/finished attempt evidence."""
    def __init__(self, endpoint, protocol, output, *, opener=urllib.request.urlopen):
        if endpoint not in ('http://hermes-model:11434', 'http://localhost:11434'):
            raise ValueError('Unapproved model endpoint')
        self.endpoint = endpoint
        self.protocol = protocol
        self.output = Path(output)
        self.opener = opener
        self.deadline = time.monotonic() + protocol['limits']['batch_seconds']
        self.calls = 0
        self.failed = False
        self.lock = threading.Lock()

    def append(self, row):
        with (self.output / 'requests.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
            import os
            os.fsync(stream.fileno())

    def request(self, endpoint, payload=None):
        if endpoint not in ('version', 'tags', 'show', 'chat', 'ps'):
            raise ValueError('Forbidden model operation')
        started = time.monotonic()
        timeout = min(self.protocol['limits']['request_seconds'], self.deadline - started)
        if timeout <= 0:
            self.failed = True
            raise TimeoutError('Frozen batch deadline reached')
        generation = endpoint == 'chat'
        with self.lock:
            if generation and self.calls >= self.protocol['limits']['max_requests']:
                self.failed = True
                raise RuntimeError('Frozen request allowance reached')
            if generation:
                self.calls += 1
            attempt = uuid.uuid4().hex
            entry = {'attempt_id': attempt, 'status': 'started', 'utc': utc(),
                     'endpoint': endpoint, 'generation': generation, 'request': payload}
            self.append(entry)
            try:
                request = urllib.request.Request(self.endpoint + '/api/' + endpoint,
                    data=None if payload is None else json.dumps(payload, allow_nan=False).encode(),
                    headers={'Content-Type': 'application/json'})
                with self.opener(request, timeout=timeout) as response:
                    raw = response.read(4 * 1024 * 1024 + 1)
                if len(raw) > 4 * 1024 * 1024:
                    raise ValueError('Model response exceeds bounded artifact size')
                value = json.loads(raw, object_pairs_hook=unique_object)
                if generation and value.get('model') != self.protocol['manifests'][0]['frozen_model']['name']:
                    raise ValueError('Response model differs from frozen identity')
                self.append({'attempt_id': attempt, 'status': 'completed', 'utc': utc(),
                    'elapsed_seconds': time.monotonic() - started, 'response': value,
                    'raw_response_utf8': raw.decode('utf-8'), 'generation': generation})
                return value
            except Exception as error:
                self.failed = True
                self.append({'attempt_id': attempt, 'status': 'failed', 'utc': utc(),
                    'elapsed_seconds': time.monotonic() - started,
                    'error': type(error).__name__ + ': ' + str(error), 'generation': generation})
                raise

    def post(self, endpoint, payload):
        return self.request(endpoint, payload)

    def inventory(self):
        version = self.request('version')
        tags = self.request('tags')
        frozen = self.protocol['manifests'][0]['frozen_model']
        matches = [m for m in tags['models'] if m['name'] == frozen['name']]
        if len(matches) != 1 or matches[0]['digest'].removeprefix('sha256:') != frozen['revision'].removeprefix('sha256:'):
            self.failed = True
            raise ValueError('Installed model digest differs from frozen protocol')
        return {'version': version, 'model': matches[0], 'show': self.post('show', {'model': frozen['name']})}


class IntegratedAdapter:
    """History -> observed features -> routing/refresh -> an explicit model call."""
    def __init__(self, manifest, protocol_sha):
        self.manifest = manifest
        self.history = ObservationHistory()
        self.times = {}
        self.feedback = []
        self.delay = manifest['common_settings']['history_delay_turns']
        self.metadata = {'protocol_sha256': protocol_sha, 'manifest': manifest,
                         'policy': manifest['common_settings']['routing']}

    def observe(self, observation, turn, seconds, terminal):
        self.history.append(turn, observation, terminal=terminal)
        self.times[turn] = seconds

    def can_submit(self, turn):
        return turn >= self.delay

    def record_step(self, step):
        after=step['observation_after'].get('state',{}).get('player_states')
        self.feedback.append({'turn':step['turn'],'action':step['action'],
            'action_source':step['action_source'],'collision':step['collision'],
            'player_before':int(step['observation_before']['state']['player_states']),
            'player_after':None if after is None else int(after),
            'score':step['score']})

    def prepare(self, turn, seconds):
        from run_model_freeway import build_prompt
        selected = self.history.retrieve(self.delay)
        common = self.manifest['common_settings']
        policy = common['routing']['policy']
        options = common['routing']['options']
        options = copy.deepcopy(options)
        if 'modes' in options:
            options['modes'] = tuple(options['modes'])
        def choose(view):
            if policy == 'fixed':
                return (routing_rules.always_quick() if self.manifest['active_mode'] == 'quick'
                        else routing_rules.always_deliberate())
            observation = view['observation']
            cars = observation['state']['car_states']
            # These are observable proxies, not learned/validated difficulty or volatility.
            features = {'difficulty': float(len(cars))}
            if policy != 'difficulty_only':
                features['world_speed'] = sum(float(c[3]) for c in cars) / max(1, len(cars))
            if policy == 'freshness_aware':
                features['view_age_seconds'] = seconds - self.times[view['source_turn']]
            return getattr(routing_rules, policy)(**features, **options)
        mode = choose(selected)
        refreshed = mode == 'refresh'
        if refreshed:
            selected = self.history.retrieve(0)
            mode = choose(selected)
            if mode == 'refresh':
                raise ValueError('Refresh did not converge; no unbounded refresh loop is permitted')
        observation = selected['observation']
        payload = {'model': self.manifest['frozen_model']['name'], 'stream': False,
            'think': self.manifest['modes'][mode]['think'], 'keep_alive': '5m',
            'messages': [{'role': 'user', 'content': build_prompt(observation,
                self.manifest['pressure']['value'], common['prompt'], common['board'],
                [row for row in self.feedback if row['turn']<=selected['source_turn']])}],
            'options': copy.deepcopy(common['model_options'])}
        if common.get('response_contract')=='assess_then_act_v1':
            from freeway_decision import SCHEMA,instruction
            payload['format']=copy.deepcopy(SCHEMA)
            payload['messages'][0]['content']=payload['messages'][0]['content'].replace(
                'Return only U, D, or S.',instruction())
        return observation, self.times[selected['source_turn']], payload, {
            'policy': policy, 'selected_mode': mode, 'refresh_requested': refreshed,
            'source_turn': selected['source_turn'], 'current_turn': turn,
            'actual_turn_age': selected['actual_turn_age']}


def pairing_record(manifest, seed, episode, seconds, error=''):
    if manifest['common_settings']['routing']['policy'] != 'fixed':
        raise ValueError('Adaptive policies cannot be mislabeled as fixed-mode comparisons')
    completed = episode is not None and episode['summary']['episode_ended'] and not error
    measurements = [d.get('output_tokens') for d in episode['decisions']] if episode else []
    tokens = sum(measurements) if measurements and all(type(n) is int for n in measurements) else None
    controls = {k: v for k, v in manifest.items() if k not in ('active_mode', 'output_path')}
    return {'scenario': 'Freeway-wall-clock-development-v1', 'start': str(seed),
        'difficulty': config_digest(manifest['environment']), 'pressure': config_digest(manifest['pressure']),
        'observation_condition': 'delay-turns-' + str(manifest['common_settings']['history_delay_turns']),
        'model_identity': manifest['frozen_model']['revision'], 'mode': manifest['active_mode'],
        'shared_settings': controls, 'mode_settings': manifest['modes'][manifest['active_mode']],
        'status': 'completed' if completed else 'failed', 'error': '' if completed else error or 'Episode did not terminate',
        'evidence_kind': 'measured', 'outcome': episode['summary']['final_score'] if episode else None,
        'seconds': seconds, 'tokens': tokens}


def evaluation_development_guard(records, protocol=None, output=None):
    """A development batch must never be certified as a held-out comparison."""
    if protocol is None:
        return {'comparison_allowed': False, 'issues': [{'code': 'development_only',
            'location': 'protocol', 'detail': 'Development data are not held-out evidence.'}],
            'recorded_episodes': len(records)}
    manifest = protocol['manifests'][0]
    config = {'model': manifest['frozen_model'], 'settings': {
        'common': manifest['common_settings'], 'pressure': manifest['pressure']},
        'modes': manifest['modes']}
    policies = {m: {'policy': 'fixed', 'mode': m} for m in ('quick', 'deliberate')}
    starts = {str(s): {'seed': s, 'environment': manifest['environment']['name']}
              for split in manifest['seeds'].values() for s in split}
    bundle = {'schema_version': 1, 'frozen_config': config,
        'frozen_config_digest': config_digest(config), 'policies': policies,
        'policy_digests': {p: config_digest(v) for p,v in policies.items()},
        'conditions': {'wall-clock': {'environment': manifest['environment'], 'pressure': manifest['pressure']}},
        'starts': starts, 'splits': {k: [str(s) for s in v] for k,v in manifest['seeds'].items()},
        'sources': protocol['sources'], 'episodes': []}
    for row in records:
        episode = {'episode_id': 'dev-'+row['start']+'-'+row['mode'],
            'start_id': row['start'], 'condition_id': 'wall-clock', 'policy_id': row['mode'],
            'status': row['status'], 'development_record': row}
        for key, value in [('frozen_config',config), ('start',starts[row['start']]),
                           ('condition',bundle['conditions']['wall-clock']), ('policy',policies[row['mode']])]:
            episode[key]=value;episode[key+'_digest']=config_digest(value)
        name=episode['episode_id']+'.evaluation.json'
        save(output/name,episode)
        episode={**episode,'source':{'path':name,'sha256':digest_bytes((output/name).read_bytes())}}
        bundle['episodes'].append(episode)
    save(output/'evaluation-bundle.json',bundle)
    report = audit(bundle, output)
    report['comparison_allowed'] = False
    report['issues'].append({'code': 'development_only', 'location': 'protocol',
        'detail': 'No held-out start was run. Development evidence cannot pass the held-out gate.'})
    return report


def require_gpu(protocol, running):
    """Require observed VRAM placement, not merely an available GPU device."""
    if protocol.get('required_accelerator') != 'nvidia-gpu':
        return
    name=protocol['manifests'][0]['frozen_model']['name']
    matches=[m for m in running.get('models',[]) if m.get('name',m.get('model'))==name]
    if (len(matches)!=1 or type(matches[0].get('size_vram')) is not int
            or type(matches[0].get('size')) is not int or matches[0]['size']<=0
            or matches[0]['size_vram']/matches[0]['size']<0.9):
        raise ValueError('GPU protocol requires at least 90% served-model placement in VRAM; no CPU fallback')


def fresh_state_checks(protocol,client,output,frozen):
    """Development-only comprehension checks; counterfactuals are never policy input."""
    import realtimegym
    from run_model_freeway import parse_action
    rows=[]
    for index,case in enumerate(protocol.get('static_checks',[])):
        for mode in ('quick','deliberate'):
            row={'case':index,'seed':case['seed'],'prefix':case['prefix'],'mode':mode,
                'timing_mode':'frozen_state_no_world_advance','status':'missing','passed':False}
            if client.failed:
                row['error']='Not attempted after inference failure';rows.append(row);continue
            env,_,_=realtimegym.make('Freeway-v0',seed=case['seed'],render=False)
            obs,done=env.reset()
            manifest=copy.deepcopy(next(m for m in protocol['manifests'] if m['active_mode']==mode))
            adapter=IntegratedAdapter(manifest,frozen);adapter.observe(obs,0,0,False)
            for action in case['prefix']:
                before=copy.deepcopy(obs);obs,done,score,collision=env.step(action)
                if done:raise ValueError('Static setup terminated before the question')
                adapter.observe(obs,int(env.game_turn),0,False)
                adapter.record_step({'turn':int(env.game_turn),'action':action,'action_source':'static_setup',
                    'collision':bool(collision),'score':float(score),
                    'observation_before':before,'observation_after':obs})
            _,_,payload,_=adapter.prepare(int(env.game_turn),0)
            clock=f'The world advances approximately every {manifest["pressure"]["value"]} seconds and applies S while you think. '
            text=payload['messages'][0]['content']
            if text.count(clock)!=1:raise ValueError('Static timing override did not match the prompt')
            payload['messages'][0]['content']=text.replace(clock,
                'FROZEN-STATE DIAGNOSTIC: the world is paused while you answer. Choose for the immediate next turn. ')
            started=time.monotonic();response=None;error=None
            try:response=client.post('chat',payload)
            except Exception as exc:error=type(exc).__name__+': '+str(exc)
            elapsed=time.monotonic()-started
            contract=manifest['common_settings'].get('response_contract','single_action')
            chosen=parse_action(response,error,contract)
            # Compute reference outcomes only AFTER the call; they are not in its payload.
            outcomes={}
            for action in 'UDS':
                trial=copy.deepcopy(env);_,terminal,score,collision=trial.step(action)
                outcomes[action]={'collision':bool(collision),'terminal':bool(terminal),'score':float(score)}
            row.update(status='failed' if error else 'completed',elapsed_seconds=elapsed,
                request=payload,response=response,error=error,parsed_action=chosen,
                counterfactuals_for_analysis_only=outcomes,
                passed=chosen is not None and (not outcomes[chosen]['collision'] or
                    all(o['collision'] for o in outcomes.values())))
            if contract=='assess_then_act_v1':
                from freeway_decision import parse
                table=parse((response or {}).get('message',{}).get('content',''))
                predictions=None if table is None else {
                    action:0 in table[key] for action,key in [('U','up_next_cells'),('S','stay_next_cells'),('D','down_next_cells')]}
                row['model_predicted_collisions']=predictions
                row['assessment_correct']=predictions is not None and all(
                    predictions[a]==outcomes[a]['collision'] for a in 'UDS')
                row['passed']=row['passed'] and row['assessment_correct']
            save(output/f'static-{index}-{mode}.json',row);rows.append(row)
    return {'passed':all(row['passed'] for row in rows),'checks':rows,
        'scope':'Development comprehension only; simulator reference labels were never supplied to the model.'}


def run_protocol(protocol, output, endpoint):
    from run_model_freeway import run_episode, parse_action
    from freshness_audit import audit_episode
    from replay_freeway import replay, plain
    validate_protocol(protocol)
    output = Path(output)
    # Root supervisor precreates an empty, owner-writable output directory.
    if list(output.iterdir()):
        raise ValueError('Refuse existing run output: no automatic inference replay')
    save(output / 'protocol.json', protocol)
    frozen = config_digest(protocol)
    save(output / 'protocol-freeze.json', {'utc': utc(), 'sha256': frozen})
    (output/'sources').mkdir()
    for role, reference in protocol['sources'].items():
        raw=(Path('/sources')/role).read_bytes()
        if digest_bytes(raw) != reference['sha256'] or reference['path'] != 'sources/'+role:
            raise ValueError('Source snapshot differs from frozen protocol: '+role)
        (output/reference['path']).write_bytes(raw)
    client = RecordedOllama(endpoint, protocol, output)
    inventory = client.inventory()
    save(output / 'runtime-before.json', inventory)
    records=[]; artifacts=[]
    try:
        model = protocol['manifests'][0]['frozen_model']['name']
        warm = {'model': model, 'messages': [{'role': 'user', 'content': 'Return only S.'}],
            'think': False, 'stream': False, 'keep_alive': '5m',
            'options': {**protocol['manifests'][0]['common_settings']['model_options'], 'num_predict': 8}}
        response = client.post('chat', warm)
        save(output / 'warmup.json', {'request': warm, 'response': response})
        if parse_action(response) != 'S':
            raise ValueError('Warmup invalid; stop instead of retrying or hiding it')
        if protocol.get('required_accelerator'):
            running=client.request('ps')
            save(output/'accelerator-after-warmup.json',running)
            require_gpu(protocol,running)
        gate=fresh_state_checks(protocol,client,output,frozen)
        save(output/'static-comprehension-gate.json',gate)
        for seed, mode in (protocol['order'] if gate['passed'] else []):
            manifest = copy.deepcopy(next(m for m in protocol['manifests'] if m['active_mode'] == mode))
            common = manifest['common_settings']
            name = f'seed-{seed}-{mode}.json'
            args = SimpleNamespace(model=model, seed=seed, model_seed=common['model_options']['seed'],
                thinking='on' if mode == 'deliberate' else 'off', tick_seconds=manifest['pressure']['value'],
                prompt=common['prompt'], board=common['board'], probe_delay=None,
                log_path=str(output / name), skip_warmup=True, max_steps=protocol['limits']['max_steps'])
            args.response_contract=common.get('response_contract','single_action')
            start=time.monotonic();episode=None;error=''
            try:
                episode,_=run_episode(args, client=client, adapter=IntegratedAdapter(manifest, frozen))
                episode=plain(episode)
                if client.failed: error='Recorded inference failure; no retry'
                save(output / (name+'.replay.json'), replay(episode))
                save(output / (name+'.freshness.json'), audit_episode(episode))
                artifacts.append(name)
            except Exception as exc:
                error=type(exc).__name__+': '+str(exc)
            records.append(pairing_record(manifest, seed, episode, time.monotonic()-start, error))
            save(output / (name+'.record.json'), records[-1])
            if error or not episode or not episode['summary']['episode_ended']:
                break
        # Keep every unattempted planned cell explicit after a stop.
        done={(row['start'],row['mode']) for row in records}
        for seed, mode in protocol['order']:
            if (str(seed),mode) not in done:
                manifest=next(m for m in protocol['manifests'] if m['active_mode']==mode)
                row=pairing_record(manifest,seed,None,None,
                    'Not attempted after stop' if gate['passed'] else 'Not attempted: fresh-state comprehension gate failed')
                row.update(status='missing',outcome=None,seconds=None,tokens=None)
                records.append(row)
        save(output / 'records.json', records)
        save(output / 'comparison.json', analyze(records))
        save(output / 'held-out-gate.json', evaluation_development_guard(records, protocol, output))
        save(output / 'runtime-after.json', client.inventory())
        result={'status':'review', 'protocol_sha256':frozen, 'episodes':artifacts,
            'recorded_cells':len(records),'completed_cells':sum(r['status']=='completed' for r in records),
            'static_comprehension_gate_passed':gate['passed'],
            'held_out_executed':False,'inference_charge_usd':0,
            'limitation':'Development pilot only; no adaptive-policy or held-out gain claim.'}
        save(output / 'result.json', result)
        return result
    except Exception as exc:
        save(output / 'failure.json', {'utc':utc(),'error':type(exc).__name__+': '+str(exc),
            'protocol_sha256':frozen,'requests_started':client.calls,'held_out_executed':False})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--endpoint',default='http://hermes-model:11434')
    args=parser.parse_args()
    protocol=json.loads(args.protocol.read_text(),object_pairs_hook=unique_object)
    print(json.dumps(run_protocol(protocol,args.output,args.endpoint)))

if __name__=='__main__': main()
