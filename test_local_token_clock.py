"""Synthetic collector/scoring tests; no model calls or experimental claims."""
import copy,hashlib,json,pathlib,tempfile,unittest
from age_study.common import RATES,AGES,HORIZON_AFTER_ACTION,SPLITS,make_env,build_prompt,plain
from local_token_clock import SOURCE_PATHS,validate_proposal,collect_calls,score_calls


def fixture():
    root=pathlib.Path(__file__).resolve().parent
    p={'kind':'review_only_local_token_clock_pilot','execution_authorized':False,
        'heldout_execution':False,'policy_training':False,'unmeasured_interruption_conditions':[],
        'tokens_per_world_turn':list(RATES),'observation_ages_turns':list(AGES),
        'continuation_horizon_after_latest_action':HORIZON_AFTER_ACTION,
        'splits':{key:list(v) for key,v in SPLITS.items()},
        'frozen_model':{'name':'qwen3:8b','revision':'a'*64},
        'sources':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in SOURCE_PATHS},
        'budget':{'max_runtime_seconds':1200,'request_timeout_seconds':180,
            'max_model_calls_including_warmup':5,'paid_model_api_cap_usd':0,'automatic_retries':0},'requests':[]}
    for seed in (2,3):
        env,actual=make_env('E',seed,'UUU');obs=env.observe()
        for mode in ('quick','deliberate'):
            p['requests'].append({'seed':seed,'real_seed':actual,'prefix':'UUU','mode':mode,'snapshot':plain(obs),
                'request':{'model':'qwen3:8b','think':mode=='deliberate','stream':False,'keep_alive':'5m',
                    'messages':[{'role':'user','content':build_prompt(obs,mode=='deliberate')}],
                    'options':{'seed':7,'temperature':0.6,'top_p':0.95,'num_predict':8192,'num_ctx':16384}}})
    return p


class Collector(unittest.TestCase):
    def test_exact_prompts_controls_and_development_scope(self):
        p=fixture();validate_proposal(p,pathlib.Path(__file__).resolve().parent)
        for edit in ('seed','prompt','rate','source','budget'):
            value=copy.deepcopy(p)
            if edit=='seed':value['requests'][0]['seed']=5
            if edit=='prompt':value['requests'][0]['request']['messages'][0]['content']='tampered'
            if edit=='rate':value['tokens_per_world_turn']=[10]
            if edit=='source':value['sources']['age_study/common.py']='b'*64
            if edit=='budget':value['budget']['paid_model_api_cap_usd']=1
            with self.subTest(edit=edit),self.assertRaises(ValueError):validate_proposal(value,pathlib.Path(__file__).resolve().parent)

    def test_wrong_actions_are_scored_and_no_interruption_arms_are_invented(self):
        class Fake:
            failed=False
            def post(self,endpoint,payload):return {'model':'qwen3:8b','done_reason':'stop',
                'eval_count':4002 if payload['think'] else 2,'message':{'content':'U'}}
        p=fixture()
        with tempfile.TemporaryDirectory() as d:calls=collect_calls(p,Fake(),pathlib.Path(d))
        self.assertEqual(len(calls),4);self.assertTrue(all(c['status']=='completed' for c in calls))
        scored=score_calls(p,calls)
        self.assertEqual(len(scored['rows']),24);self.assertEqual(scored['completed_pairs'],2)
        self.assertEqual(scored['interruption_conditions'],[])
        self.assertEqual({r['mode'] for r in scored['rows']},{'quick','deliberate'})
        for seed in (2,3):
            for rate in RATES:
                for age in AGES:
                    subset=[r for r in scored['rows'] if (r['seed'],r['tokens_per_world_turn'],r['observation_age_turns'])==(seed,rate,age)]
                    self.assertEqual(subset[0]['common_horizon_turns'],subset[1]['common_horizon_turns'])

    def test_failed_call_is_not_retried_and_missing_cells_remain(self):
        class Fake:
            failed=False
            attempts=0
            def post(self,*args):self.attempts+=1;raise TimeoutError('SYNTHETIC failure')
        c=Fake()
        with tempfile.TemporaryDirectory() as d:calls=collect_calls(fixture(),c,pathlib.Path(d))
        self.assertEqual(c.attempts,1)
        self.assertEqual([r['status'] for r in calls],['failed','missing','missing','missing'])
        scored=score_calls(fixture(),calls)
        self.assertEqual(scored['completed_pairs'],0);self.assertEqual(len(scored['rows']),24)
        self.assertTrue(all(r['status']=='unscored' for r in scored['rows']))

    def test_invalid_answer_has_no_fallback_action(self):
        class Fake:
            failed=False
            def post(self,*args):return {'done_reason':'length','eval_count':8192,'message':{'content':'U'}}
        with tempfile.TemporaryDirectory() as d:calls=collect_calls(fixture(),Fake(),pathlib.Path(d))
        self.assertTrue(all(c['status']=='invalid' and c['action'] is None for c in calls))
        self.assertEqual(score_calls(fixture(),calls)['completed_pairs'],0)

if __name__=='__main__':unittest.main()
