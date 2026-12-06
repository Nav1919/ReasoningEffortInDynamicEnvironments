"""Frozen after the fresh-board development challenge; no hidden labels."""
import json

from calibrated_gpt_router import features


def rule(f):
    # Medium had the only observed advantage on mandatory retreats. High
    # did not improve safety and incurred a truncation. Time budget includes
    # the configured router overhead when applicable.
    return ('medium' if {'U','S'}.issubset(f['blocked_next'])
            and f['age_turns']==0
            and f['expected_actor_seconds']['medium']+f['router_allowance_seconds']<f['seconds_per_turn']
            else 'low')


def route_request(f):
    prompt=('Choose low or medium GPT reasoning effort, never a movement action. '
            'Default LOW. Choose MEDIUM only when all three conditions hold: '
            'U and S both appear blocked; age_turns is zero; medium actor seconds '
            'plus router allowance is less than seconds_per_turn. Otherwise LOW. '
            'Examples: blocked U,S, age 0, total 2.5, turn 4 -> medium; '
            'blocked U only -> low; blocked U,S, age 2 -> low; total 2.5, turn 1 -> low. '
            'Return exactly low or medium.\n'+json.dumps(f,sort_keys=True))
    return dict(model='qwen3:8b',think=False,stream=False,keep_alive='20m',
                messages=[dict(role='user',content=prompt)],options=dict(seed=7,temperature=0.6,top_p=0.95,num_predict=16,num_ctx=16384))
