"""Synthetic boundary tests; these are not model experiment results."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from integrated_freeway import (validate_protocol, RecordedOllama,
    IntegratedAdapter, pairing_record, evaluation_development_guard, require_gpu, fresh_state_checks)


def protocol():
    base = {'frozen_model': {'name': 'qwen3:8b', 'revision': 'a'*64},
        'simulator': {'name': 'Freeway', 'revision': 'synthetic-test'},
        'environment': {'name': 'Freeway-v0', 'difficulty': {'variant': 'native-default'}},
        'pressure': {'control': 'tick_seconds', 'value': 1, 'units': 'seconds',
                     'semantics': 'wall clock; waiting action S'},
        'common_settings': {'history_delay_turns': 0, 'prompt': 'progress_source', 'board': 'structured',
            'routing': {'policy': 'fixed', 'options': {}},
            'model_options': {'temperature': 0.6, 'top_p': 0.95, 'seed': 7,
                              'num_predict': 512, 'num_ctx': 4096}},
        'modes': {'quick': {'think': False}, 'deliberate': {'think': True}},
        'active_mode': 'quick', 'seeds': {'development': [0,1,2,3], 'held_out': [5,6,7]},
        'output_path': 'quick'}
    second = copy.deepcopy(base)
    second.update(active_mode='deliberate', output_path='deliberate')
    return {'schema_version': 1, 'kind': 'development', 'manifests': [base,second],
        'reserved_seeds': [5,6,7], 'run_seeds': [0,1],
        'order': [[0,'quick'],[0,'deliberate'],[1,'deliberate'],[1,'quick']],
        'limits': {'batch_seconds': 1200,'request_seconds': 120,'max_requests':64,'max_steps':100},
        'spending_cap_usd':0,'held_out_authorized':False}


class Boundaries(unittest.TestCase):
    def test_fresh_state_gate_keeps_reference_out_of_requests(self):
        try:import realtimegym
        except ImportError:self.skipTest('Pinned simulator test runs in Docker')
        p=protocol()
        for m in p['manifests']:m['common_settings']['prompt']='source_grounded'
        p['static_checks']=[{'seed':0,'prefix':'UUU'}];validate_protocol(p)
        class Fake:
            failed=False
            calls=[]
            def post(self,endpoint,payload):
                self.calls.append(payload)
                return {'message':{'content':'S'},'done_reason':'stop'}
        c=Fake()
        with tempfile.TemporaryDirectory() as d:
            report=fresh_state_checks(p,c,Path(d),'synthetic')
        self.assertTrue(report['passed']);self.assertEqual(len(report['checks']),2)
        self.assertTrue(report['checks'][0]['counterfactuals_for_analysis_only']['U']['collision'])
        self.assertFalse(report['checks'][0]['counterfactuals_for_analysis_only']['S']['collision'])
        for request in c.calls:
            text=request['messages'][0]['content']
            self.assertIn('world is paused',text)
            self.assertNotIn('world advances approximately',text)
            self.assertNotIn('counterfactual',text)
            self.assertNotIn('safe_actions',text)
        p['static_checks'][0]['seed']=5
        with self.assertRaises(ValueError):validate_protocol(p)

    def test_gpu_limits_and_real_vram_requirement(self):
        p=protocol()
        for m in p['manifests']:
            m['common_settings']['model_options'].update(num_predict=8192,num_ctx=16384)
        with self.assertRaises(ValueError):validate_protocol(p)
        p['required_accelerator']='nvidia-gpu';p['limits']['max_requests']=401;validate_protocol(p)
        p['limits']['max_requests']=513
        with self.assertRaises(ValueError):validate_protocol(p)
        p['limits']['max_requests']=401
        for running in ({'models':[]},{'models':[{'name':'qwen3:8b','size':100,'size_vram':0}]},
                        {'models':[{'name':'qwen3:8b','size':100,'size_vram':89}]}):
            with self.assertRaises(ValueError):require_gpu(p,running)
        require_gpu(p,{'models':[{'name':'qwen3:8b','size':100,'size_vram':100}]})

    def test_valid_and_frozen_drift(self):
        p=protocol(); validate_protocol(p)
        p['manifests'][1]['common_settings']['model_options']['seed']=9
        with self.assertRaises(ValueError): validate_protocol(p)

    def test_reserved_order_and_budget(self):
        for field,value in [('run_seeds',[5]),('order',[[0,'quick']]),
                            ('held_out_authorized',True),('spending_cap_usd',1)]:
            p=protocol();p[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError): validate_protocol(p)
        for value in (True,0,1201):
            p=protocol();p['limits']['batch_seconds']=value
            with self.assertRaises(ValueError): validate_protocol(p)

    def test_actual_environment_and_digest(self):
        for change in ('environment','digest','tick','options'):
            p=protocol()
            for m in p['manifests']:
                if change=='environment':m['environment']['name']='unsupported'
                if change=='digest':m['frozen_model']['revision']='z'*64
                if change=='tick':m['pressure']['value']=float('nan')
                if change=='options':m['common_settings']['model_options']['top_p']=2
            with self.subTest(change=change),self.assertRaises(ValueError):validate_protocol(p)

    def test_durable_failure_no_retry(self):
        calls=[]
        def fail(*a,**kw):
            calls.append(a)
            raise TimeoutError('synthetic timeout')
        with tempfile.TemporaryDirectory() as d:
            c=RecordedOllama('http://hermes-model:11434',protocol(),d,opener=fail)
            with self.assertRaises(TimeoutError):c.post('chat',{'model':'qwen3:8b'})
            rows=[json.loads(s) for s in (Path(d)/'requests.jsonl').read_text().splitlines()]
            self.assertEqual([r['status'] for r in rows],['started','failed'])
            self.assertEqual(rows[0]['attempt_id'],rows[1]['attempt_id'])
            self.assertTrue(c.failed);self.assertEqual(len(calls),1)

    def test_endpoint_and_request_budget(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):RecordedOllama('https://external.invalid',protocol(),d)
            c=RecordedOllama('http://hermes-model:11434',protocol(),d)
            c.calls=64
            with self.assertRaises(RuntimeError):c.post('chat',{})
            self.assertFalse((Path(d)/'requests.jsonl').exists())

    def test_digest_mismatch_before_generation(self):
        values=[{}, {'models':[{'name':'qwen3:8b','digest':'b'*64}]}]
        def response(*a,**kw):return io.BytesIO(json.dumps(values.pop(0)).encode())
        with tempfile.TemporaryDirectory() as d:
            c=RecordedOllama('http://hermes-model:11434',protocol(),d,opener=response)
            with self.assertRaises(ValueError):c.inventory()
            self.assertEqual(c.calls,0)

    def test_missing_evidence_and_development_gate(self):
        row=pairing_record(protocol()['manifests'][0],0,None,None,'not attempted')
        self.assertEqual(row['status'],'failed');self.assertIsNone(row['outcome'])
        self.assertFalse(evaluation_development_guard([row])['comparison_allowed'])

    def test_native_history_refresh_execution_and_replay(self):
        try:
            import realtimegym
        except ImportError:
            self.skipTest('Pinned simulator is exercised on the VPS')
        from run_model_freeway import run_episode
        from replay_freeway import replay, plain
        from freshness_audit import audit_episode
        env,_,_=realtimegym.make('Freeway-v0',seed=0,render=False)
        observation,_=env.reset()
        manifest=protocol()['manifests'][0]
        manifest['common_settings']['history_delay_turns']=1
        manifest['common_settings']['routing']={'policy':'freshness_aware','options':{
            'difficulty_threshold':1,'world_speed_threshold':1,'refresh_age_seconds':0.5,
            'modes':['quick']*4}}
        adapter=IntegratedAdapter(manifest,'synthetic')
        adapter.observe(observation,0,0,False);adapter.observe(observation,1,1,False)
        _,when,_,route=adapter.prepare(1,1.1)
        self.assertTrue(route['refresh_requested']);self.assertEqual(route['source_turn'],1)
        self.assertEqual(when,1)
        manifest=protocol()['manifests'][0]
        class FakeClient:
            failed=False
            def post(self,endpoint,payload):
                return {} if endpoint=='show' else {'model':'qwen3:8b','message':{'content':'U'},
                    'done_reason':'stop','eval_count':1,'prompt_eval_count':1}
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(model='qwen3:8b',seed=0,model_seed=7,thinking='off',tick_seconds=0.01,
                prompt='progress_source',board='structured',probe_delay=None,log_path=str(Path(d)/'episode.json'),
                skip_warmup=True,max_steps=5)
            episode,_=run_episode(args,client=FakeClient(),adapter=IntegratedAdapter(manifest,'synthetic'))
            episode=plain(episode)
            self.assertEqual(replay(episode)['verified_turns'],5)
            self.assertTrue(any(s['action_source']=='model' for s in episode['steps']))
            self.assertGreater(audit_episode(episode)['decision_count'],0)
            self.assertTrue((Path(d)/'episode.json.partial').exists())


if __name__=='__main__':unittest.main()
