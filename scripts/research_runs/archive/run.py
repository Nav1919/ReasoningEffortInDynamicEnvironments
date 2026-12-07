"""One bounded local GPU pilot, durable reservations, no automatic replay.

Run: python work/local-experiments/run.py prepare
     python work/local-experiments/run.py run RUN_ID PROTOCOL_SHA256
No task-provided code or credentials are mounted; only the frozen source tree
and simulator dependency subdirectory enter the experiment container.
"""
import argparse,datetime,hashlib,json,msvcrt,os,pathlib,re,shutil,sqlite3,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
STATE_ROOT=ROOT
WORKSPACE=ROOT.parent.parent
REPO=WORKSPACE/'work/experiment-integration'
IMAGE='research-codex-worker:0.163.0'
OLLAMA='ollama/ollama@sha256:292ee7945dfc3d5840a181f3ab86fedb1e66703e02c8af98b50f4da56b7e278c'
NETWORK='hermes-local-experiments'
EXPECTED_MODEL='500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41'
PRIOR_RESERVED_SECONDS=1200  # Preserved VPS reservation; never silently refunded.

def cmd(*a):return subprocess.check_output(a,text=True,stderr=subprocess.STDOUT).strip()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):
    with pathlib.Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def helpers():
    sys.path.insert(0,str(ROOT/'code'))
    from integrated_freeway import validate_protocol
    from evaluation_audit import config_digest
    return validate_protocol,config_digest
def base(name=None):
    args=['docker','run','--network',NETWORK,'--read-only','--user','10000:10000',
        '--cap-drop','ALL','--security-opt','no-new-privileges','--memory','2g','--cpus','4',
        '--pids-limit','128','--tmpfs','/tmp:rw,nosuid,nodev,size=128m',
        '--mount',f'type=bind,src={ROOT / "code"},dst=/code,readonly',
        '--mount','type=volume,src=research-worker-home,dst=/reference,readonly,volume-subpath=research/freeway',
        '--mount',f'type=bind,src={ROOT / "sources"},dst=/sources,readonly',
        '--workdir','/code','--env','PYTHONPATH=/code:/reference/source/src:/reference/site-packages',
        '--env','PYGAME_HIDE_SUPPORT_PROMPT=1','--env','SDL_VIDEODRIVER=dummy',
        '--env','PYTHONDONTWRITEBYTECODE=1','--entrypoint','/usr/bin/python3.13',IMAGE]
    if name:args[2:2]=['--name',name]
    else:args[2:2]=['--rm']
    return args

def prepare(prompt_strategy='progress_source',static_gate=False,decision_table=False):
    if (ROOT/'protocol.json').exists():raise ValueError('Inspect the existing freeze; no overwrite')
    if cmd('git','-C',str(REPO),'status','--porcelain'):raise ValueError('Commit the tested runner before freezing')
    code=ROOT/'code';code.mkdir(exist_ok=False)
    sources=ROOT/'sources';sources.mkdir(exist_ok=False)
    archive=sources/'runner'
    subprocess.run(['git','-C',str(REPO),'archive','--format=tar.gz','-o',str(archive),'HEAD'],check=True)
    import tarfile
    with tarfile.open(archive) as t:t.extractall(code,filter='data')
    simulator=WORKSPACE/'outputs/experiment-handoff-20261206/runs/dev-pilot-20261206/sources/simulator'
    shutil.copyfile(simulator,sources/'simulator');shutil.copyfile(code/'routing_rules.py',sources/'policies')
    with tarfile.open(sources/'simulator') as t:
        expected_source={m.name.removeprefix('./'):hashlib.sha256(t.extractfile(m).read()).hexdigest()
            for m in t.getmembers() if m.isfile()}
    check_source=('import sys,json,pathlib,hashlib; expected=json.loads(sys.argv[1]); '
        'root=pathlib.Path("/reference/source"); '
        'assert all(hashlib.sha256((root/k).read_bytes()).hexdigest()==v for k,v in expected.items()), "Simulator source drift"; '
        'import numpy,pygame,realtimegym; '
        'assert numpy.__version__=="2.2.6" and pygame.version.ver=="2.6.1"; '
        'print(json.dumps({"verified_simulator_files":len(expected),"numpy":numpy.__version__,"pygame":pygame.version.ver}))')
    environment=json.loads(subprocess.check_output(base()+['-c',check_source,json.dumps(expected_source)],text=True))
    save(ROOT/'environment-verification.json',environment)
    # Inventory is not generation; all generation follows the frozen protocol.
    inventory=json.loads(subprocess.check_output(base()+['-c',
        'import urllib.request;print(urllib.request.urlopen("http://hermes-model:11434/api/tags",timeout=15).read().decode())'],text=True))
    model=next(m for m in inventory['models'] if m['name']=='qwen3:8b')
    if model['digest']!=EXPECTED_MODEL:raise ValueError('Installed local model differs from the frozen model')
    revision=cmd('git','-C',str(REPO),'rev-parse','HEAD')
    refs={role:{'path':'sources/'+role,'sha256':sha(sources/role),
        'revision':'3d5b3ef37dafee25ca2e8d2e8d71f5fe842eda7b' if role=='simulator' else revision}
        for role in ('runner','simulator','policies')}
    sys.path.insert(0,str(code))
    from test_integrated_freeway import protocol
    validate,digest=helpers();p=protocol()
    gpu=cmd('nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader')
    identity={'accelerator':gpu,'ollama_image':OLLAMA,
        'runner_image':cmd('docker','image','inspect','--format','{{.Id}}',IMAGE),
        'runner_revision':revision,'platform':'Windows Docker Desktop Linux / GPU',
        'scientific_environment':environment}
    for manifest in p['manifests']:
        manifest['frozen_model']['revision']=EXPECTED_MODEL
        manifest['simulator']['revision']=refs['simulator']['revision']
        manifest['common_settings']['model_options'].update(num_predict=8192,num_ctx=16384)
        manifest['common_settings']['execution_context']=identity
        manifest['common_settings']['prompt']=prompt_strategy
        if decision_table:manifest['common_settings']['response_contract']='assess_then_act_v1'
    p.update(required_accelerator='nvidia-gpu',sources=refs,runner_revision=revision,
        runtime_image=identity['runner_image'],authorization={'source':'Owner: lets just run experiments locally',
            'scope':'One bounded development pilot, zero inference fees, preserve prior VPS reservation'},
        interpretation={'starts':'Reused development 0 and 1; validation 4 and held-out 5,6,7 untouched',
            'context':'Local GPU development pilot, separate from CPU and historical evidence',
            'stop':'One batch then review; preserve timeouts, invalid/truncated answers and missing cells'})
    p['limits']['request_seconds']=180
    p['limits']['max_requests']=401  # Four 100-turn cells plus the recorded warmup.
    if static_gate:
        p['static_checks']=[{'seed':0,'prefix':'UUU'}]
        p['limits']['max_requests']=403
        p['authorization']['source']='Owner: analyze and fix what was wrong'
        p['authorization']['scope']='One grounded-interface development check and live rerun, within remaining shared allowance'
    if ROOT!=STATE_ROOT:shutil.copyfile(STATE_ROOT/'watchdog.ps1',ROOT/'watchdog.ps1')
    validate(p);save(ROOT/'protocol.json',p);save(ROOT/'installation.json',{'sources':refs,'identity':identity})
    save(ROOT/'protocol-freeze.json',{'utc':utc(),'sha256':digest(p)})
    print(json.dumps({'protocol':str(ROOT/'protocol.json'),'sha256':digest(p),'identity':identity}),flush=True)

def database(root=None):
    c=sqlite3.connect((root or STATE_ROOT)/'ledger.sqlite');c.execute('pragma journal_mode=WAL')
    c.execute('create table if not exists runs (id text primary key, sha text unique, reserved_seconds integer, '
        'state text, started_utc text, ended_utc text)');c.commit();return c

def reserve(c,run_id,digest,seconds):
    c.execute('begin immediate')
    used=c.execute('select coalesce(sum(reserved_seconds),0) from runs').fetchone()[0]
    if PRIOR_RESERVED_SECONDS+used+seconds>3600:
        c.rollback();raise ValueError('Combined owner runtime allowance exhausted')
    try:
        c.execute('insert into runs values (?,?,?,?,?,?)',(run_id,digest,seconds,'reserved',utc(),None));c.commit()
    except BaseException:c.rollback();raise

def run(run_id,expected):
    if not re.fullmatch('dev-[a-z0-9-]{1,48}',run_id):raise ValueError('Invalid run ID')
    validate,digest=helpers();p=json.loads((ROOT/'protocol.json').read_text());validate(p)
    if digest(p)!=expected:raise ValueError('Protocol freeze mismatch')
    installation=json.loads((ROOT/'installation.json').read_text())
    if p['sources']!=installation['sources'] or p['runtime_image']!=installation['identity']['runner_image']:
        raise ValueError('Runner installation mismatch')
    if cmd('docker','image','inspect','--format','{{.Id}}',IMAGE)!=p['runtime_image']:raise ValueError('Image changed')
    if not json.loads(cmd('docker','network','inspect',NETWORK))[0]['Internal']:raise ValueError('Network boundary changed')
    for role,ref in p['sources'].items():
        if sha(ROOT/'sources'/role)!=ref['sha256']:raise ValueError('Frozen source changed')
    import tarfile
    with tarfile.open(ROOT/'sources/runner') as t:
        for member in t.getmembers():
            if member.isfile():
                target=(ROOT/'code'/member.name).resolve()
                if not target.is_relative_to(ROOT/'code'):raise ValueError('Source escape')
                if sha(target)!=hashlib.sha256(t.extractfile(member).read()).hexdigest():raise ValueError('Code changed')
    model=json.loads(cmd('docker','inspect','hermes-local-experiment-model'))[0]
    if (any(model['NetworkSettings']['Ports'].values()) or
        set(model['NetworkSettings']['Networks'])!={NETWORK} or not model['HostConfig']['DeviceRequests']):
        raise ValueError('Model exposure or GPU configuration changed')
    active=cmd('docker','ps','--filter','name=hermes-local-experiment-dev-','--format','{{.Names}}')
    if active:raise ValueError('Another local experiment is still active; inspect it before resuming')
    c=database();reserve(c,run_id,expected,p['limits']['batch_seconds'])
    output=ROOT/'runs'/run_id;output.mkdir(parents=True,exist_ok=False)
    name='hermes-local-experiment-'+run_id
    args=base(name)
    index=args.index('--workdir')
    args[index:index]=['--mount',f'type=bind,src={ROOT / "protocol.json"},dst=/protocol.json,readonly',
        '--mount',f'type=bind,src={output},dst=/output']
    args+=['-m','integrated_freeway','/protocol.json','/output']
    started=time.monotonic();state='failed';exitcode=None
    c.execute('update runs set state=? where id=?',('running',run_id));c.commit()
    # Prevent sleep while this single experiment is executing; restore on exit.
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000|0x00000001)
    try:
        # Separate process retains the hard deadline if this supervisor crashes.
        watchdog=subprocess.Popen(['powershell.exe','-NoProfile','-WindowStyle','Hidden',
            '-File',str(ROOT/'watchdog.ps1'),'-Container',name,'-Seconds',str(p['limits']['batch_seconds']),
            '-Receipt',str(ROOT/(run_id+'.watchdog.json'))],
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.DETACHED_PROCESS,
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        with (ROOT/(run_id+'.console.log')).open('x',encoding='utf-8') as log:
            proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
            try:exitcode=proc.wait(timeout=p['limits']['batch_seconds'])
            except subprocess.TimeoutExpired:
                subprocess.run(['docker','kill',name],capture_output=True,timeout=20);proc.wait(timeout=30)
                state='deadline-stopped'
            else:state='review' if exitcode==0 else 'failed'
    except BaseException:
        subprocess.run(['docker','kill',name],capture_output=True,timeout=20);state='interrupted'
        raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        # Clear any request that outlived its client deadline; never retry it.
        if state!='review':subprocess.run(['docker','stop','--time','5','hermes-local-experiment-model'],capture_output=True,timeout=30)
        info=cmd('docker','inspect',name)
        (ROOT/(run_id+'.container.json')).write_text(info,encoding='utf-8')
        receipt={'run_id':run_id,'protocol_sha256':expected,'state':state,'exit_code':exitcode,
            'elapsed_seconds':time.monotonic()-started,'finished_utc':utc(),
            'reserved_seconds':p['limits']['batch_seconds'],'prior_vps_reserved_seconds':PRIOR_RESERVED_SECONDS,
            'owner_total_allowance_seconds':3600,'artifacts':str(output),'held_out_executed':False}
        save(ROOT/(run_id+'.receipt.json'),receipt)
        c.execute('update runs set state=?,ended_utc=? where id=?',(state,utc(),run_id));c.commit()
        print(json.dumps(receipt),flush=True)
    return 0 if state=='review' else 1

def main():
    global ROOT
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('id',nargs='?');parser.add_argument('sha256',nargs='?')
    parser.add_argument('--profile');parser.add_argument('--prompt',default='progress_source')
    parser.add_argument('--static-gate',action='store_true');parser.add_argument('--decision-table',action='store_true');a=parser.parse_args()
    if a.profile:
        if not re.fullmatch('[a-z0-9-]{1,48}',a.profile):parser.error('Invalid profile name')
        ROOT=STATE_ROOT/'profiles'/a.profile
        if a.action=='prepare':ROOT.mkdir(parents=True,exist_ok=False)
        elif not ROOT.is_dir():parser.error('Unknown prepared profile')
    with (STATE_ROOT/'execution.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if a.action=='prepare':prepare(a.prompt,a.static_gate,a.decision_table);return 0
        if not a.id or not a.sha256:parser.error('run requires ID and exact protocol SHA256')
        return run(a.id,a.sha256)

if __name__=='__main__':raise SystemExit(main())
