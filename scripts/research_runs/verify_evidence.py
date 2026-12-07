"""Verify the December 6 research handoff offline. No model calls or credentials.

Run from repo root: python scripts/research_runs/verify_evidence.py
Add --replay in the pinned Freeway environment to verify recent trajectory
and snapshot scores against the simulator.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'evidence/20261206-adaptive-effort'
sys.path.insert(0,str(REPO))


def digest(data):return hashlib.sha256(data).hexdigest()


def read(path):
    if path.exists():return path.read_bytes()
    return gzip.decompress(path.with_name(path.name+'.gz').read_bytes())


def records(path):return [json.loads(line) for line in read(path).splitlines() if line.strip()]


def verify_manifest():
    m=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
    for r in m['files']:
        p=ROOT/r['path'];stored=p.read_bytes()
        assert digest(stored)==r['stored_sha256'],r['path']
        data=gzip.decompress(stored) if r['compression']=='gzip' else stored
        assert digest(data)==r['content_sha256'],r['path']
    for r in m['archived_collectors']:
        assert digest((REPO/r['path']).read_bytes())==r['published_sha256'],r['path']
    return len(m['files']),len(m['archived_collectors'])


def verify_episode_journals():
    from age_study.common import make_env,plain,player_y
    settings={'gpt-freshness-episodes-20261206':'E','gpt-hybrid-episodes-20261206':'E',
              'gpt-hard-speed-episodes-20261206':'H','gpt-multistep-planning-20261206':'H',
              'partial-gpt-risk-20261206':'H','partial-memory-ablation-20261206':'H',
              'frozen-closed-loop-20261206':'H'}
    episodes=turns=0
    for name,difficulty in settings.items():
        folder=ROOT/'runs'/name
        for path in sorted(folder.glob('*.jsonl*')):
            logical=path.with_suffix('') if path.suffix=='.gz' else path
            events=records(logical)
            if not events or events[0].get('event')!='initial':continue
            seed=int(logical.name.split('-')[0]);env,_=make_env(difficulty,seed);n=0
            for event in events:
                if event.get('event') not in ('initial','transition'):continue
                state=event['state']
                for step in state.get('applied',[]):
                    _,done,score,hit=env.step(step['action']);n+=1
                    assert n==step['turn'] and bool(hit)==step['collision'] and bool(done)==step['terminal'] and float(score)==step['score'] and player_y(env)==step['y'],(name,seed,n)
                assert plain(env.observe())==state['observation'],(name,seed,n)
            episodes+=1;turns+=n
    return episodes,turns


def verify_snapshot_scores():
    from age_study.common import make_env,player_y,step_outcome
    from age_study.replay import evaluate
    count=0
    for name in ('partial-snapshot-study-20261206','clock-policy-validation-20261206','clock-policy-heldout-20261206'):
        root=ROOT/'runs'/name;protocol=json.loads(read(root/'protocol.json'));cases={c['id']:c for c in protocol['cases']}
        responses=json.loads(read(root/'results.json'));fixed={(r['id'],r['memory'],r['effort']):r for r in responses}
        for c in cases.values():
            env,_=make_env('H',c['seed'],c['prefix']);assert {a:not step_outcome(env,a)[1] for a in 'USD'}==c['safe']
        for row in json.loads(read(root/'timed-replay.json')):
            if row['status']!='scored':continue
            c=cases[row['id']];env,_=make_env('H',c['seed'],c['prefix']);h=max(r['wait'] for r in row['rows'])+5
            for x in row['rows']:
                actor=fixed[(row['id'],x['memory'],x['effort'])]
                expected=evaluate(env,player_y(env),x['wait'],actor['action'],h)
                assert all(x[k]==v for k,v in expected.items()),(name,row['id'],x.get('policy'))
                count+=1
    return count


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--replay',action='store_true');a=parser.parse_args()
    files,drivers=verify_manifest();out=dict(manifest_files=files,archived_collectors=drivers)
    if a.replay:
        out['episodes'],out['game_transitions']=verify_episode_journals();out['snapshot_policy_scores']=verify_snapshot_scores()
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
