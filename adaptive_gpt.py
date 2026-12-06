"""Matched Freeway decisions with a local Qwen router and a fixed GPT actor.

Transport is injected by the operator; this module never reads credentials or
starts network requests on import. Every attempted request is returned to the
caller for durable recording. No retries or action substitution.
"""
import time

import json

from age_study.common import parse_action, split_of

EFFORTS = ('low', 'medium', 'high')
POLICIES = (*EFFORTS, 'adaptive')


def board_prompt(snapshot):
    from decision_model_experiments.actor_agent import build_actor_prompt
    obs = snapshot['observation']
    return build_actor_prompt('Observation:\n' + json.dumps(obs),
                              obs['state']['player_states'])


def router_request(snapshot, age, seconds_per_turn):
    if age < 0 or seconds_per_turn <= 0:
        raise ValueError('Invalid timing context')
    prompt = board_prompt(snapshot) + '\n\n' + (
        'Instead of choosing a move, select the reasoning effort for a separate Freeway decision model. '
        'Consider ambiguity, collision risk, observation age and the cost of '
        'waiting while cars move. Low is quickest; high may improve accuracy '
        'but risks stale information. Reply with exactly low, medium or high.\n'
        f'Observation age: {age} turns. Seconds per turn: {seconds_per_turn}.\n'
    )
    return {'model': 'qwen3:8b', 'think': False, 'stream': False,
            'messages': [{'role': 'user', 'content': prompt}],
            'options': {'seed': 7, 'temperature': 0.6, 'top_p': 0.95,
                        'num_predict': 16, 'num_ctx': 16384}}


def actor_request(snapshot, model, effort, max_output_tokens):
    if effort not in EFFORTS or not model or max_output_tokens < 16:
        raise ValueError('Invalid actor configuration')
    # Same literal actor input and token ceiling for all four policies.
    prompt = board_prompt(snapshot) + '\nReply with exactly one letter: U, D, or S.'
    return {'model': model, 'input': prompt, 'reasoning': {'effort': effort},
            'max_output_tokens': max_output_tokens, 'store': False}


def _attempt(send, request, extract):
    start = time.monotonic()
    record = {'request': request, 'status': 'failed', 'response': None, 'value': None}
    try:
        response = send(request)
        record['response'] = response
        record['value'] = extract(response)
        record['status'] = 'completed' if record['value'] is not None else 'invalid'
    except Exception as exc:
        # Do not persist exception text that may contain authorization headers.
        record['error_type'] = type(exc).__name__
    record['elapsed_seconds'] = time.monotonic() - start
    return record


def _route(response):
    if response.get('done') is not True or response.get('done_reason') != 'stop':
        return None
    value = response.get('message', {}).get('content', '').strip().lower()
    return value if value in EFFORTS else None


def _action(response):
    if response.get('status') != 'completed':
        return None
    content = [c['text'] for item in response.get('output', [])
               if item.get('type') == 'message' and item.get('role') == 'assistant'
               for c in item.get('content', []) if c.get('type') == 'output_text']
    return parse_action(''.join(content))


def collect_case(snapshot, *, model, max_output_tokens, age, seconds_per_turn,
                 qwen, gpt, record_attempt):
    """One development case, four independent actor requests, one router call.

    Caller supplies approved transports and a durable attempt recorder. Router
    receives only the observation and timing; never answer keys or GPT results.
    A missing routing choice leaves the adaptive arm unscored.
    """
    if split_of(snapshot['seed']) != 'train' or snapshot['split'] != 'train':
        raise ValueError('Only development seeds are permitted')
    route = _attempt(qwen, router_request(snapshot, age, seconds_per_turn), _route)
    record_attempt('router', route)
    rows = []
    for policy in POLICIES:
        effort = route['value'] if policy == 'adaptive' else policy
        if effort is None:
            rows.append({'policy': policy, 'status': 'unscored', 'effort': None})
            continue
        result = _attempt(gpt, actor_request(snapshot, model, effort, max_output_tokens), _action)
        record_attempt(policy, result)
        rows.append({'policy': policy, 'effort': effort, 'status': result['status'],
                     'action': result['value'], 'usage': (result['response'] or {}).get('usage'),
                     'reported_model': (result['response'] or {}).get('model'),
                     'elapsed_seconds': result['elapsed_seconds'] +
                     (route['elapsed_seconds'] if policy == 'adaptive' else 0)})
    return {'snapshot_id': snapshot['id'], 'age': age, 'seconds_per_turn': seconds_per_turn,
            'router': route, 'policies': rows}


def score_case(snapshot, collected):
    """Offline common-horizon wall-time replay; not full live play."""
    from age_study.common import make_env, player_y, HORIZON_AFTER_ACTION
    from age_study.replay import evaluate
    env, _ = make_env(snapshot['difficulty'], snapshot['seed'], snapshot['prefix'])
    rows = collected['policies']
    if any(row['status'] != 'completed' for row in rows):
        return {'status': 'unscored', 'reason': 'Incomplete matched comparison'}
    waits = [collected['age'] + int(row['elapsed_seconds'] / collected['seconds_per_turn'])
             for row in rows]
    horizon = max(waits) + 1 + HORIZON_AFTER_ACTION
    return {'status': 'scored', 'horizon': horizon,
            'rows': [dict(policy=row['policy'], wait_turns=wait,
                          **evaluate(env, player_y(env), wait, row['action'], horizon))
                     for row, wait in zip(rows, waits)]}
