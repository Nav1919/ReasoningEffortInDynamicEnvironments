"""Host operator for the exact owner-approved token-clock proposal.

Uses the existing private GPU service, global lock/ledger, pinned simulator and
deadline watchdog. It never calls task-provided code or starts local Hermes.
"""
import argparse,ctypes,datetime,hashlib,importlib.util,json,msvcrt,pathlib,shutil,subprocess,tarfile,time
ROOT=pathlib.Path(__file__).resolve().parent;WORKSPACE=ROOT.parent.parent
PROFILE=ROOT/'profiles/token-clock-v1';REPO=WORKSPACE/'work/experiment-integration'
PROPOSAL=WORKSPACE/'outputs/freeway-repair-20261206/proposed-token-clock-pilot.json'
APPROVED_SHA='be00c3410eade0dd2e8eeb62a6b11a8f13f7f4a0a941d01ba40d864090e1fb82'
RUN='dev-token-clock-20261206'
spec=importlib.util.spec_from_file_location('host_framework',ROOT/'run.py')
host=importlib.util.module_from_spec(spec);spec.loader.exec_module(host)
host.ROOT=PROFILE
def cmd(*a):return subprocess.check_output(a,text=True,stderr=subprocess.STDOUT).strip()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):host.save(path,value)


def prepare():
    if sha(PROPOSAL)!=APPROVED_SHA:raise ValueError('Approved proposal bytes changed')
    if cmd('git','-C',str(REPO),'status','--porcelain'):raise ValueError('Commit tested collector before staging')
    PROFILE.mkdir(parents=True,exist_ok=False);(PROFILE/'code').mkdir();(PROFILE/'sources').mkdir();(PROFILE/'approved').mkdir()
    sources=PROFILE/'sources';archive=sources/'runner'
    subprocess.run(['git','-C',str(REPO),'archive','--format=tar.gz','-o',str(archive),'HEAD'],check=True)
    with tarfile.open(archive) as t:t.extractall(PROFILE/'code',filter='data')
    shutil.copyfile(ROOT/'sources/simulator',sources/'simulator')
    shutil.copyfile(PROFILE/'code/age_study/replay.py',sources/'policies')
    shutil.copyfile(ROOT/'watchdog.ps1',PROFILE/'watchdog.ps1')
    shutil.copyfile(PROPOSAL,PROFILE/'approved/proposal.json')
    baseline=json.loads((ROOT/'installation.json').read_text())
    if cmd('docker','image','inspect','--format','{{.Id}}',host.IMAGE)!=baseline['identity']['runner_image']:
        raise ValueError('Pinned scientific image changed')
    gpu=cmd('nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader')
    if gpu!=baseline['identity']['accelerator']:raise ValueError('Local accelerator/driver identity changed')
    refs={role:{'sha256':sha(sources/role)} for role in ('runner','simulator','policies')}
    approval={'approved':True,'proposal_sha256':APPROVED_SHA,
        'source':'Owner approval in this Codex chat','decision':'Approve the token-clock pilot',
        'recorded_utc':host.utc(),'max_runtime_seconds':1200,'paid_model_api_cap_usd':0}
    save(PROFILE/'approved/approval.json',approval)
    installation={'proposal_sha256':APPROVED_SHA,'collector_revision':cmd('git','-C',str(REPO),'rev-parse','HEAD'),
        'runner_image':baseline['identity']['runner_image'],'accelerator':gpu,'sources':refs,
        'ollama_image':json.loads((ROOT/'runtime.json').read_text())['image']}
    save(PROFILE/'approved/installation.json',installation)
    with tarfile.open(sources/'simulator') as t:
        expected={m.name.removeprefix('./'):hashlib.sha256(t.extractfile(m).read()).hexdigest()
            for m in t.getmembers() if m.isfile()}
    code=('import json,sys,pathlib,hashlib; d=json.loads(sys.argv[1]); root=pathlib.Path("/reference/source"); '
        'assert all(hashlib.sha256((root/k).read_bytes()).hexdigest()==v for k,v in d.items()); '
        'import numpy,pygame; assert numpy.__version__=="2.2.6" and pygame.version.ver=="2.6.1"; '
        'from local_token_clock import validate_proposal; '
        'p=json.load(open("/approved/proposal.json"));validate_proposal(p,"/code"); '
        'print(json.dumps({"proposal_validated":True,"verified_simulator_files":len(d),"model_calls":0}))')
    args=host.base();args[args.index('--network')+1]='none'
    index=args.index('--workdir');args[index:index]=['--mount',f'type=bind,src={PROFILE / "approved"},dst=/approved,readonly']
    result=json.loads(subprocess.check_output(args+['-c',code,json.dumps(expected)],text=True))
    save(PROFILE/'preflight.json',result)
    print(json.dumps({'prepared':True,'profile':str(PROFILE),'proposal_sha256':APPROVED_SHA,
        'collector_revision':installation['collector_revision'],'preflight':result}),flush=True)


def run():
    if sha(PROFILE/'approved/proposal.json')!=APPROVED_SHA:raise ValueError('Approved proposal changed')
    p=json.loads((PROFILE/'approved/proposal.json').read_text())
    installation=json.loads((PROFILE/'approved/installation.json').read_text())
    approval=json.loads((PROFILE/'approved/approval.json').read_text())
    if approval.get('approved') is not True or approval['proposal_sha256']!=APPROVED_SHA:raise ValueError('Approval receipt mismatch')
    if cmd('docker','image','inspect','--format','{{.Id}}',host.IMAGE)!=installation['runner_image']:raise ValueError('Image drift')
    if not json.loads(cmd('docker','network','inspect',host.NETWORK))[0]['Internal']:raise ValueError('Model network changed')
    for role,ref in installation['sources'].items():
        if sha(PROFILE/'sources'/role)!=ref['sha256']:raise ValueError('Source archive drift')
    with tarfile.open(PROFILE/'sources/runner') as archive:
        for member in archive.getmembers():
            if member.isfile():
                path=(PROFILE/'code'/member.name).resolve()
                if not path.is_relative_to(PROFILE/'code'):raise ValueError('Source path escape')
                if sha(path)!=hashlib.sha256(archive.extractfile(member).read()).hexdigest():raise ValueError('Code changed')
    model=json.loads(cmd('docker','inspect','hermes-local-experiment-model'))[0]
    if model['Image']!=cmd('docker','image','inspect','--format','{{.Id}}',installation['ollama_image']):raise ValueError('Model server image changed')
    if (not model['State']['Running'] or any(model['NetworkSettings']['Ports'].values())
            or set(model['NetworkSettings']['Networks'])!={host.NETWORK} or not model['HostConfig']['DeviceRequests']):
        raise ValueError('Private GPU model runtime not ready')
    if cmd('docker','ps','--filter','name=hermes-local-experiment-dev-','--format','{{.Names}}'):
        raise ValueError('Another experiment is active; preserve it')
    digest=hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    c=host.database();host.reserve(c,RUN,digest,1200)
    output=PROFILE/'runs'/RUN;output.mkdir(parents=True,exist_ok=False)
    name='hermes-local-experiment-'+RUN;args=host.base(name);index=args.index('--workdir')
    args[index:index]=['--mount',f'type=bind,src={PROFILE / "approved"},dst=/approved,readonly',
        '--mount',f'type=bind,src={output},dst=/output']
    args+=['-m','local_token_clock','/approved/proposal.json','/approved/approval.json','/approved/installation.json','/output']
    c.execute('update runs set state=? where id=?',('running',RUN));c.commit()
    started=time.monotonic();state='failed';exitcode=None
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000|0x00000001)
    try:
        subprocess.Popen(['powershell.exe','-NoProfile','-WindowStyle','Hidden','-File',str(PROFILE/'watchdog.ps1'),
            '-Container',name,'-Seconds','1200','-Receipt',str(PROFILE/(RUN+'.watchdog.json'))],
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.DETACHED_PROCESS,
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        with (PROFILE/(RUN+'.console.log')).open('x',encoding='utf-8') as log:
            proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
            try:exitcode=proc.wait(timeout=1200)
            except subprocess.TimeoutExpired:
                subprocess.run(['docker','kill',name],capture_output=True,timeout=20);proc.wait(timeout=30);state='deadline-stopped'
            else:state='review' if exitcode==0 else 'failed'
    except BaseException:
        subprocess.run(['docker','kill',name],capture_output=True,timeout=20);state='interrupted';raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if state=='review':subprocess.run(['docker','exec','hermes-local-experiment-model','ollama','stop','qwen3:8b'],capture_output=True,timeout=30)
        else:subprocess.run(['docker','stop','--time','5','hermes-local-experiment-model'],capture_output=True,timeout=30)
        inspect=subprocess.run(['docker','inspect',name],capture_output=True,text=True,timeout=20)
        (PROFILE/(RUN+'.container.json')).write_text(inspect.stdout)
        receipt={'run_id':RUN,'protocol_sha256':digest,'proposal_sha256':APPROVED_SHA,'state':state,
            'exit_code':exitcode,'elapsed_seconds':time.monotonic()-started,'reserved_seconds':1200,
            'finished_utc':host.utc(),'collector_revision':installation['collector_revision'],
            'artifacts':str(output),'heldout_executed':False,'paid_model_api_used':False}
        save(PROFILE/(RUN+'.receipt.json'),receipt)
        c.execute('update runs set state=?,ended_utc=? where id=?',(state,host.utc(),RUN));c.commit()
        print(json.dumps(receipt),flush=True)
    return 0 if state=='review' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);a=parser.parse_args()
    with (ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if a.action=='prepare':prepare()
        else:raise SystemExit(run())
