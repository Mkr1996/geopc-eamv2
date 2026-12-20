"""Perlmutter continuation of GeoPC 63472498. Standard library on the login node."""
import argparse, ast, fcntl, hashlib, json, os, re
import shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
HOME = Path.home()
PM = HOME / 'geopc-pm'
CODE = HOME / 'geopc-research'
MS = Path(os.environ.get('MEMSCALE_ROOT', HOME/'memscale-e3sm')).resolve()
SCR = Path(os.environ.get('PSCRATCH', '/PSCRATCH-not-set'))
DATA = SCR/'geopc-e3sm'
RES = SCR/'geopc-research'
R08 = RES/'0012-QT/r08'
W = RES/'0012-QT/world'
BASE = DATA/'1y-QT-12-3351bf21'
PREP = DATA/'5y-QT-12-9d3a1bd6'
STATE = SCR/'geopc-next-63472498'
LOGS = STATE/'logs'
LEDGER = STATE/'jobs.json'
BACK = HOME/'geopc-results'/'next'
PROJ, GPU = 'm5289', 'm5289_g'
KNOWN = dict(world1='63503295',prep5='63503310')
SEEDS = [100,101,102,103,104]
VERSION='d668fd21e3399039314ea8276c05c1f90a1198dc83d0382b4a761fb3de20ddde'
TOKEN='f85a99686a1ea9347064955cfe81a9d09708124ecd0e4a239ae8eccd495470fb'
# (name, nodes, minutes, successful prerequisite). The two known jobs are never submitted.
TASKS = [('gpu',1,30,'pilot1'), ('pilot5',1,240,'prep5'), ('world5',1,600,'pilot5'),
         ('mpi1',1,45,'world1'), ('mpi2',2,30,'mpi1'), ('mpi4',4,30,'mpi2'),
         ('mpi8',8,30,'mpi4'), ('prep10',1,300,'world5'), ('pilot10',1,360,'prep10'),
         ('world10',1,1080,'pilot10')]
EXT = [('ext'+str(n),n,45 if n==1 else 30,'world1' if n==1 else 'ext'+str(n//2))
       for n in (1,2,4,8)]
SPECS = {k:(n,w,p) for k,n,w,p in TASKS+EXT}


def need(expr, why):
    if not expr:
        raise RuntimeError(str(why))


def read(p):
    return json.loads(p.read_text())


def save(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile('w', dir=p.parent, delete=False) as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,p)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def key(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()


def call(*a):
    r=subprocess.run(list(map(str,a)),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                     universal_newlines=True)
    need(r.returncode==0, str(a[0])+" failed. "+r.stderr.strip()[-900:]+" "+r.stdout.strip()[-250:])
    return r.stdout.strip()


def base(y):
    if y==1: return BASE
    if y==5: return PREP
    conf=read(BASE/'pilot_status.json')['config']
    conf['period']=str(y)+'y'
    return DATA/(conf['period']+'-QT-12-'+key(conf)[:8])


def year(k):
    if k.startswith(('gpu','mpi','ext')): return 1
    return int(re.search(r'\d+$',k).group())


def out(k):
    if k.startswith('prep'): return base(year(k))
    if k.startswith(('mpi','ext')): return STATE/k[:3]/k[3:]
    y=year(k)
    p=RES/('0012-QT' if y==1 else '0012-QT-'+str(y)+'y')
    return p/('world' if k.startswith('world') else 'r08')


def report(k,j):
    if k.startswith('prep'): tag='report'
    elif k.startswith('world'): tag='world'
    elif k.startswith('mpi'): tag='tiered_mpi-'+k[3:]
    elif k.startswith('ext'): tag='external_client-'+k[3:]
    elif k=='gpu': tag='gpu'
    else: tag='pilot'
    return out(k)/('geopc-'+tag+'-'+str(j)+'.zip')


def pinned(k):
    # Verify the exact scientific code from the region 8 report.
    modules='utils data baselines checks circuit geometry training experiment scoring'.split()
    need(key({m:sha(CODE/(m+'.py')) for m in modules})==VERSION,
         'Research source differs from job 63472498. Keep the pilot files unchanged.')
    if k.startswith(('mpi','ext')) or k=='gpu':
        need(sha(CODE/'systems.py')=='5b9a0eb7c204a0de84113afa74f91a3765338d5aa5cc84a56556693e12a507ca',
             'The frozen replay code changed.')
    if k in ('prep10','pilot5','world5','pilot10','world10'):
        need(sha(PM/'prepare.py')=='a79adbc4406b6fcd1f4bbc6c20bacdbe4c146fd7aeb9af7eccadd49c538b4fa7',
             'Wrong preprocessing version.')
    if k.startswith(('mpi','ext')):
        need((MS/'memscale_e3sm/store.py').is_file(), 'Set MEMSCALE_ROOT to the checkout')
    if k.startswith('ext'):
        need(re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*',
                          os.getenv('MEMSCALE_FACTORY','')), 'Set the verified external module:function first.')


def archive(k,j):
    p=report(k,j)
    if p.is_file(): return p
    for b in [BACK, HOME/'geopc-results']:
        if (b/p.name).is_file(): return b/p.name
    raise RuntimeError('Missing report '+str(p))


def verify(k,j,full=False):
    d=out(k)
    if k.startswith('prep'):
        b=read(d/'pilot_status.json')
        yr=year(k)
        conf=read(BASE/'pilot_status.json')['config']
        conf['period']=str(yr)+'y'
        ph=b["phases"][conf['period']]
        need(str(b['job'])==j and b['status']=='COMPLETE' and b['config']==conf and
             ph['records']==1460*yr and ph['columns']==64800 and b['region']==8 and
             b['targets_per_condition_per_time']==4 and not b['training_started'],
             'Preparation metadata mismatch for '+k)
        need(read(d/'inventory/e3sm_metadata.json')['status']=='PASS' and
             read(d/'preprocessed/provenance.json')['status']=='COMPLETE' and
             read(d/ph['masks'])['status']=='COMPLETE', 'Incomplete inventory, blocks or masks')
    elif k=='gpu':
        with zipfile.ZipFile(archive(k,j)) as z:
            g=json.loads(z.read('systems/gpu.json'))
            need(json.loads(z.read('frozen.json'))['token']==TOKEN and
                 g['verification']['pass'] and g['verification']['device']=='cuda' and
                 g['job']==j and g['cpu']['rows']==g['cuda']['rows']>0 and
                 all(len(g[m]['inference_s'])==3 and all(t>0 for t in g[m]['inference_s'])
                     for m in ('cpu','cuda')), 'GPU verification incomplete')
    elif k.startswith(('mpi','ext')):
        b=read(d/'result.json')
        need(b['status']=='PASS' and b['job']==j and b['nodes']==int(k[3:]) and
             b['identity']['token']==read(W/'frozen.json')['token'] and
             b['identity']['backend']==('tiered_mpi' if k.startswith('mpi') else 'external_client')
             and len(b['summary'])==2, 'Missing or mismatched benchmark')
    else:
        s,f,p=[read(d/(a+'.json')) for a in ['status','frozen','protocol']]
        w=k.startswith('world')
        n=1460*year(k)
        ntest=n-n*85//100-8
        need(str(s['job'])==j and s['stage']=='COMPLETE' and not s['fixture'] and
             s['test_opened'] and s['world']==p['world']==w and p['period']==str(year(k))+'y'
             and p['version']==f['version']==VERSION and s['token']==f['token']==key(p)
             and p['test_seeds']==f['seeds']==SEEDS and
             s['total_test_rows_per_method']==ntest*36*5*(12 if w else 1) and
             sha(d/'metrics/validation.csv')==f['validation'] and
             read(d/'checks/year.json')['pass'] and read(d/'checks/month.json')['pass'],
             'Frozen metrics or sample counts differ for '+k)
        if k=='pilot1': need(f['token']==TOKEN,'Unexpected pilot')
        if w:
            need(all((d/'models'/('r%02d.pt'%r)).is_file() for r in range(12)),
                 "Missing regional expert model")
        if full:
            call(sys.executable,CODE/'review.py',archive(k,j))
    if full:
        with zipfile.ZipFile(archive(k,j)) as z:
            need(z.testzip() is None, 'ZIP failed CRC '+k)


def config_digest():
    return key({p:sha(HERE/p) for p in ['run.sh','worker.sh','next.py','managed.py','benchmark.py']})


def ledger():
    return read(LEDGER) if LEDGER.exists() else {}


def joblog(k,j):
    if k=='prep5': return PREP/'logs'/(j+'.out')
    if k=='world1': return W.parent/'logs'/(j+'.out')
    return LOGS/(j+'.out')


def states(ids):
    ids=sorted(set(ids))
    if not ids: return {}
    need(all(i.isdigit() for i in ids), 'Non-numeric Slurm job ID')
    result={}
    try:
        rows=call('sacct','-X','-n','-P','-j',','.join(ids),'--format=JobIDRaw,State,ExitCode')
        for line in rows.splitlines():
            a=line.strip().split('|')
            if len(a)>=3 and a[0] in ids:
                st=a[1].split()[0].rstrip('+')
                if st=='COMPLETED' and a[2]!='0:0': st='FAILED'
                result[a[0]]=st
    except RuntimeError as e:
        print('Accounting unavailable.',e)
    live=call('squeue','-h','-u',os.environ['USER'],'-o','%i|%T|%R')
    for line in live.splitlines():
        a=line.strip().split('|')
        if len(a)>1 and a[0] in ids: result[a[0]]=a[1]
    return {i:result.get(i,'UNKNOWN') for i in ids}


ACTIVE={'PENDING','CONFIGURING','RUNNING','COMPLETING','SUSPENDED','RESIZING',
        'REQUEUED','REQUEUE_FED','SIGNALING','STAGE_OUT'}
FAILED={'FAILED','TIMEOUT','CANCELLED','NODE_FAIL','BOOT_FAIL','OUT_OF_MEMORY',
        'DEADLINE','PREEMPTED','REVOKED','SPECIAL_EXIT'}



def quota():
    line=call("showquota")
    print('\n'.join(s for s in line.splitlines() if any(k in s.lower() for k in ['pscratch','home'])))
    need('pscratch' in line.lower(), "No scratch quota shown")
    def gib(v):
        m=re.fullmatch(r'([\d,.]+)\s*([KMGTPE]?)(?:i?B)?',v,re.I)
        if not m: return None
        return float(m[1].replace(',',''))*1024**((' KMGTPE'.index(m[2].upper()) if m[2] else 0)-3)
    for s in line.splitlines():
        columns=[u.strip() for u in s.strip('| ').split('|')]
        if len(columns)<3 or columns[0].lower()!='pscratch': continue
        used,cap=map(gib,columns[1:3])
        if used is not None and cap is not None: return cap-used
    return None


def budgets():
    text=call("iris")
    vals={PROJ:0.,GPU:0.}
    rows=[s.split() for s in text.splitlines() if s.strip()]
    head=next((r for r in rows if r[0].lower()=="project"),[])
    need([s.lower().replace("used","charged") for s in head[1:5]]==
         ['charged(user)','allocated(user)','charged','allocated'],'Check iris output first')
    for r in rows:
        if r[0] in vals:
            used,limit,spent,cap=map(lambda x:float(x.replace(",","")),r[1:5])
            vals[r[0]]=min(limit-used,cap-spent)
    print("Available node hours before commitments", vals)
    return vals


def schedule(k, parent_id, pending):
    n,w,par=SPECS[k]
    account=GPU if k=='gpu' else PROJ
    args=['-A',account,'-C','gpu' if k=='gpu' else 'cpu','-q','shared' if k=='gpu' else 'regular',
          '-t',str(w),'-N',str(n),'-n',str(n),'--ntasks-per-node=1','--cpus-per-task=32',
          '--licenses=cfs,scratch','--job-name=geo-'+k,'--output='+str(LOGS/'%j.out'),
          '--chdir='+str(HERE)]
    if k=='gpu': args+=['--gpus-per-task=1']
    script=[str(HERE/'worker.sh'),k,par,parent_id,str(base(year(k))),str(out(k)),
            str(n),config_digest(),str(MS)]
    call('sbatch','--test-only',*args,*script)
    if pending:
        args+=['--dependency=afterok:'+parent_id,'--kill-on-invalid-dep=yes']
    answer=call('sbatch','--parsable',*args,*script)
    job=answer.split(';')[0]
    need(job.isdigit(),'Unexpected response from sbatch. Check squeue before retrying. '+answer)
    return job


def current():
    jobs=ledger()
    ids={**KNOWN, **{k:h[-1]['id'] for k,h in jobs.items() if h}}
    # The user may have resumed a parent through the original launcher.
    # Only accept the same recorded action and scope, from the same project tree.
    replacements={}
    for k,history,action in [('world1',W.parent/'jobs.txt',['world','world']),
                             ('prep5',PREP/'logs/jobs.txt',['pilot'])]:
        if history.is_file():
            sequence=[r[0] for r in (line.split() for line in history.read_text().splitlines())
                      if len(r)>1 and r[1:]==action and r[0].isdigit()]
            if ids[k] in sequence and sequence[-1]!=ids[k]:
                replacements[k]=sequence[-1]
    raw=states([*ids.values(),*replacements.values()])
    for k,new in replacements.items():
        if raw[ids[k]] in FAILED:
            ids[k]=new
    s={k:raw[j] for k,j in ids.items()}
    for k in s:
        if s[k]=='COMPLETED':
            try: verify(k,ids[k])
            except Exception as e:
                s[k]='CHECK'
                print("Review",k, str(e)[:220])
    ids['pilot1']='63472498'
    s['pilot1']='COMPLETED'
    return jobs, ids, s


def submit(a):
    need(not os.getenv('SLURM_JOB_ID'),"Submit from a Perlmutter login shell")
    LOGS.mkdir(exist_ok=True,parents=True)
    with (STATE/'submit.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify('pilot1','63472498')
        jobs,ids,s=current()
        to_run=(EXT if a.action=='external' else TASKS if a.action=='all' or a.long
                else TASKS[:7])
        submit_now=a.action!='plan'
        remaining=budgets()
        free=quota()
        # Conservative full walltime allowance for known jobs still in the queue.
        for k,st in s.items():
            if st not in ACTIVE and st!='UNKNOWN': continue
            account=GPU if k=='gpu' else PROJ
            if k in KNOWN: reserve={'world1':10,'prep5':5}[k]
            else:
                n,w,_=SPECS[k]
                reserve=n*w/60
            remaining[account]-=reserve
        print('Known parent jobs',[(k,ids[k],s[k]) for k in KNOWN])
        print('After allowance for tracked active jobs',remaining)
        requested={PROJ:0.,GPU:0.}
        waiting=[]
        for k,n,w,par in [t for t in to_run if t[0]=="gpu"]:
            state=s.get(k)
            if state in ACTIVE or state=='COMPLETED':
                print('Keep',k,ids[k],state)
                continue
            if state and (state not in FAILED or not a.retry):
                waiting.append((k,state+' for '+ids[k]))
                continue
            if k.startswith(('ext','mpi')):
                other='ext' if k.startswith('mpi') else 'mpi'
                if any(st in ACTIVE for name,st in s.items() if name.startswith(other)):
                    waiting.append((k,'wait for the other MPI series to finish'))
                    continue
            if s.get(par) not in ACTIVE|{'COMPLETED','PLAN'}:
                waiting.append((k,'prerequisite '+par+' '+str(s.get(par,'not submitted'))))
                continue
            # An original launcher submission for a later period must not be duplicated.
            if k.startswith(('world','pilot','prep')):
                d=out(k)
                oldfile=d/('pilot_status.json' if k.startswith('prep') else 'status.json')
                if oldfile.is_file() and not state:
                    waiting.append((k,'untracked existing output '+str(oldfile)))
                    continue
                prevlog=(d/'logs/jobs.txt' if k.startswith('prep') else d.parent/'jobs.txt')
                if prevlog.is_file():
                    lines=[l.split() for l in prevlog.read_text().splitlines() if l.strip()]
                    if lines:
                        other=lines[-1][0]
                        if states([other])[other] in ACTIVE|{'UNKNOWN'}:
                            waiting.append((k,'separate submission '+other))
                            continue
            account=GPU if k=='gpu' else PROJ
            cost=n*w/60
            if not (remaining[account]>=cost):
                waiting.append((k,'allocation '+account))
                continue
            if k=='prep10' and (free is None or free<14600*64800*33*4/2**30):
                waiting.append((k,'verify available scratch for the 10-year blocks'))
                continue
            try:
                pinned(k)
                if submit_now:
                    j=schedule(k,ids[par],s[par]!='COMPLETED')
                else:
                    j='plan-'+k
            except (RuntimeError,OSError) as e:
                waiting.append((k,str(e)))
                continue
            if submit_now:
                jobs.setdefault(k,[]).append(dict(id=j,parent=ids[par],submitted=int(time.time()),
                      wall_min=w,nodes=n,launcher=config_digest()))
                save(LEDGER,jobs)
            s[k]='PENDING' if submit_now else 'PLAN'
            ids[k]=j
            print('Submitted' if submit_now else 'Plan',k,j,account,n,'node(s)',w,
                  'min, after',par,ids[par],flush=True)
            requested[account]+=cost
            remaining[account]-=cost
        print('New limits in node hours (GPU counted conservatively at full node)',requested)
        for name,why in waiting: print('HELD',name,why)
        if waiting: print('Other branches can proceed. Run status before retrying.')
        if submit_now: print('Track with bash "$HOME/geopc-next/run.sh" status')


def status(collect=False):
    jobs,ids,s=current()
    print('%-10s %-12s %-15s %s'%('Stage','Job ID','Slurm / check','Latest log line'))
    order=['pilot1','world1','prep5']+[t[0] for t in TASKS+EXT if t[0] in ids]
    for k in order:
        j=ids[k]
        path=joblog(k,j)
        last=''
        if path.exists():
            with path.open('rb') as f:
                f.seek(max(0,path.stat().st_size-2048))
                lines=f.read().decode(errors='replace').strip().splitlines()
                last=lines[-1][:135] if lines else ''
        print('%-10s %-12s %-15s %s'%(k,j,s[k],last))
        if s[k] in FAILED|{'CHECK','UNKNOWN'}: print("  Inspect",path)
        if k=='gpu' and s[k]=='COMPLETED':
            with zipfile.ZipFile(archive(k,j)) as z:
                v=json.loads(z.read("systems/gpu.json"))
                print('  GPU', v['gpu_name'], 'CPU/CUDA median seconds',
                      *[round(median(v[m]['inference_s']),6) for m in ['cpu','cuda']])
        if k.startswith(('mpi','ext')) and s[k]=='COMPLETED':
            for r in read(out(k)/'result.json')['summary']:
                print(' ',r['mode'],round(r['rows_per_s'],1),'rows/s, efficiency',round(r['efficiency'],3))
    if collect:
        BACK.mkdir(exist_ok=True,parents=True)
        target=BACK/'geopc-next-reports.zip'
        included=[]
        with tempfile.NamedTemporaryFile(dir=BACK,delete=False) as tmp:
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED,allowZip64=True) as z:
                for k in order:
                    if s[k]!='COMPLETED': continue
                    j=ids[k]
                    verify(k,j,True)
                    a=archive(k,j)
                    z.write(a,k+'/'+a.name)
                    with zipfile.ZipFile(a) as original:
                        if k.startswith(('pilot','world')):
                            for name in ['overall','primary','paired_differences','test_summary','channel_summary']:
                                f='metrics/'+name+'.csv'
                                z.writestr('tables/'+k+'/'+name+'.csv',original.read(f),compress_type=zipfile.ZIP_DEFLATED)
                        elif k.startswith(('mpi','ext')):
                            for f in ['scaling.csv','passes.csv','ranks.csv','result.json']:
                                z.writestr('tables/'+k+'/'+f, original.read(f),compress_type=zipfile.ZIP_DEFLATED)
                        elif k=='gpu':
                            z.writestr('tables/gpu/gpu.json',original.read('systems/gpu.json'))
                    included.append(dict(stage=k,job=j,sha256=sha(a),file=a.name))
                z.writestr('index.json',json.dumps(dict(states=s,ids=ids,included=included),indent=2))
                for f in ['run.sh','worker.sh','next.py','managed.py','benchmark.py','README.md']:
                    z.write(HERE/f,'launcher/'+f)
        os.replace(tmp.name,target)
        print('Collected only verified reports',target,flush=True)


def scan():
    # Read only relevant Python symbols. Never print source text or values.
    print("Client candidates only. A match does not establish a running service.")
    for root in [HOME/'memscale-pm-reference',HOME/'memscale-e3sm',
                 SCR/'memscale-e3sm',SCR/'memscale-followup',HOME/'chia-agentic-memscale']:
        if not root.is_dir(): continue
        print(root)
        count=0
        for d,dirs,files in os.walk(root,followlinks=False):
            dirs[:]=[x for x in dirs if x not in ['output','out','results','venv','__pycache__',
                 'node_modules','site-packages','logs','data','build','checkpoints'] and
                 not x.startswith('.') and len(Path(d).relative_to(root).parts)<5]
            for name in files:
                if not name.endswith('.py') or count>=600: continue
                p=Path(d)/name
                try:
                    if p.is_symlink() or p.stat().st_size>600000: continue
                    count+=1
                    tree=ast.parse(p.read_bytes())
                except (OSError,ValueError,SyntaxError): continue
                for node in tree.body:
                    if isinstance(node,ast.ClassDef):
                        fs={f.name for f in node.body if isinstance(f,ast.FunctionDef)}
                        if {'put','get','delete'}<=fs or 'memscale' in node.name.lower():
                            print('  ',p.relative_to(root),node.name)
                    if isinstance(node,ast.FunctionDef) and re.search('client|memscale',node.name,re.I):
                        print('  ',p.relative_to(root),node.name)


def main():
    need(os.getenv('NERSC_HOST')=='perlmutter' and os.getenv('PSCRATCH'),
         "Use your Perlmutter login shell with PSCRATCH")
    if len(sys.argv)>1 and sys.argv[1] in ('before','after'):
        _,action,k,par,j,digest=sys.argv
        need(os.environ.get('SLURM_JOB_ID') and digest==config_digest(), 'Worker or launcher changed')
        need(par==SPECS[k][2],"Incorrect dependency")
        if action=='before':
            pinned(k)
            verify(par,j,True)
        else:
            job=os.environ['SLURM_JOB_ID']
            verify(k,job,True)
            p=archive(k,job)
            BACK.mkdir(exist_ok=True,parents=True)
            tmp=BACK/(p.name+'.tmp')
            shutil.copyfile(p,tmp)
            need(sha(tmp)==sha(p),'Report backup checksum mismatch')
            os.replace(tmp,BACK/p.name)
            print("CHECKED",k,job,"report",BACK/p.name)
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','start','all','status','collect','scan','external'])
    parser.add_argument('--long',action='store_true',help='Include the ten-year sequence in plan')
    parser.add_argument('--retry',action='store_true',help='Explicitly retry failed continuation jobs')
    a=parser.parse_args()
    if a.action in ('status','collect'): status(a.action=='collect')
    elif a.action=='scan': scan()
    else: submit(a)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        print("Stopped.",type(e).__name__,str(e),file=sys.stderr)
        sys.exit(2)

