"""Offline clock calibration from an already recorded development check.

Run: python calibrate_freeway_clock.py STATIC_CHECK_DIRECTORY > NEW_REPORT.json
Uses the existing age-study rates, ages and time-matched evaluator. This is a
retrospective single-state diagnostic, not fresh inference, an online policy
episode, held-out evidence or an import into the official actor-prompt dataset.
"""
import argparse,hashlib,json,pathlib
from age_study.common import RATES,AGES,HORIZON_AFTER_ACTION,delay_turns,make_env,player_y
from age_study.replay import evaluate
from run_model_freeway import parse_action


def calibrate(root):
    root=pathlib.Path(root)
    calls={};sources=[];controls=[]
    for mode in ('quick','deliberate'):
        path=root/f'static-0-{mode}.json';row=json.loads(path.read_text())
        if (row['seed'] not in (0,1,2,3) or row['status']!='completed'
                or row['parsed_action'] not in ('U','D','S') or row.get('mode')!=mode):
            raise ValueError('Completed development actions required')
        request=row['request'];response=row['response']
        contract='assess_then_act_v1' if isinstance(request.get('format'),dict) else 'single_action'
        if parse_action(response,row.get('error'),contract)!=row['parsed_action']:
            raise ValueError('Stored action differs from the completed raw response')
        if request.get('think') is not (mode=='deliberate'):raise ValueError('Native thinking control mismatch')
        controls.append(json.dumps({k:v for k,v in request.items() if k!='think'},sort_keys=True,allow_nan=False))
        tokens=row['response'].get('eval_count')
        if type(tokens) is not int or tokens<=0:raise ValueError('Measured generation token count required')
        calls[mode]={'seed':row['seed'],'prefix':row['prefix'],'action':row['parsed_action'],
            'tokens':tokens,'wall_seconds':row['elapsed_seconds']}
        sources.append({'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    quick,deliberate=calls['quick'],calls['deliberate']
    if controls[0]!=controls[1]:raise ValueError('Frozen request controls differ between modes')
    if (quick['seed'],quick['prefix'])!=(deliberate['seed'],deliberate['prefix']):raise ValueError('Mismatched frozen state')
    env,_=make_env('E',quick['seed'],quick['prefix']);y0=player_y(env)
    paused={mode:evaluate(env,y0,0,c['action'],1+HORIZON_AFTER_ACTION) for mode,c in calls.items()}
    rows=[]
    for rate in RATES:
        delays={mode:delay_turns(c['tokens'],rate) for mode,c in calls.items()}
        for age in AGES:
            horizon=age+max(delays.values())+1+HORIZON_AFTER_ACTION
            outcomes={mode:{**evaluate(env,y0,age+delays[mode],c['action'],horizon),
                'delay_turns':delays[mode]} for mode,c in calls.items()}
            rows.append({'tokens_per_turn':rate,'initial_age_turns':age,'matched_horizon':horizon,
                'outcomes':outcomes,'deliberate_minus_quick_utility':outcomes['deliberate']['utility']-outcomes['quick']['utility']})
    return {'kind':'retrospective_development_clock_calibration','new_model_calls':0,
        'sources':sources,'calls':calls,'paused_control':paused,'rows':rows,
        'limitations':['One selected development state; no generalization claim.',
            'Recorded grounded prompt differs from the official age-study actor prompt.',
            'Time-matched greedy-safe continuation is a common simulator reference, not an LLM policy.',
            'Logical-clock counterfactuals are separate from measured wall-clock episodes.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('checks');args=parser.parse_args()
    print(json.dumps(calibrate(args.checks),indent=2))
