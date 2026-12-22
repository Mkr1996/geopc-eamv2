"""Print the reported comparisons or recompute them from the validation predictions."""
import argparse, csv, hashlib, io, json, math, re, zipfile
from pathlib import Path

N = 942624
M = ('pc_value','pc_value_matched','geopc')
COL = ('rmse','crps_z','joint_nll_per_dim_z','marginal_nll_z')
def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def table():
    with Path(__file__).with_name("GeoPC-validation.csv").open(newline='') as fh:
        rows=list(csv.DictReader(fh))
    require(len(rows)==len({r['method'] for r in rows})==11, 'Expected 11 distinct rows')
    require(all((r['split'],r['seed'],int(r['n']))==('validation','11',N) for r in rows),'Wrong split, seed or count')
    return {r['method']:tuple(float(r[c]) for c in COL) for r in rows}

def differences(data):
    print('RMSE and CRPS reductions are relative to the second method. NLL changes are first minus second.')
    for a,b in [(M[2],M[1]),(M[2],M[0]),(M[1],M[0])]:
        x,y=data[a],data[b]
        print(f'{a} vs {b}   RMSE {100*(1-x[0]/y[0]):.2f}%  CRPS {100*(1-x[1]/y[1]):.2f}%  joint NLL/d {x[2]-y[2]:+.6f}  marginal NLL {x[3]-y[3]:+.6f}')

def aggregate(path,methods,nblocks=936,nrows=N):
    import numpy as np
    support=('record','col','region','seed','mask','anchor','kind','density','g','truth_z')
    result={}
    sums={m:np.zeros(4,dtype=np.float64) for m in methods}
    count=0
    with zipfile.ZipFile(path) as z:
        files=z.namelist()
        require(len(set(files))==len(files),'Duplicate paths')
        names={m:{} for m in methods}
        for fn in files:
            p=re.fullmatch(r'predictions/(r[0-9]{2})/([^/]+)/(s11_validation_[0-9]+[.]npz)',fn)
            if p and p[2] in names:
                names[p[2]][(p[1],p[3])]=fn
        blocks=set(names[methods[0]])
        require(len(blocks)==nblocks and all(set(v)==blocks for v in names.values()),'Missing or unpaired blocks')
        for i,block in enumerate(sorted(blocks)):
            ref=None
            for m in methods:
                fn=names[m][block]
                b=z.read(fn)
                require(hashlib.sha256(b).hexdigest()==json.loads(z.read(fn+'.check'))['sha'],fn+' hash')
                with np.load(io.BytesIO(b),allow_pickle=False) as f:
                    u={key:f[key] for key in support}
                    if ref is None:
                        n=len(u['record'])
                        ref=u
                        count+=n
                        require((u['seed']==11).all() and (u['region']==int(block[0][1:])).all(),fn+' labels')
                    else:
                        for field in support:
                            require(np.array_equal(u[field],ref[field],equal_nan=True),fn+' '+field)
                    truth=u['truth_z'].astype(np.float64)
                    pred=f['mean_z'].astype(np.float64)
                    crps=f['crps_z']
                    joint=f['joint_nll_per_dim_z']
                    marg=f['marginal_nll_z']
                    require(truth.shape==pred.shape==crps.shape==marg.shape==(n,33) and joint.shape==(n,),fn+' shape')
                    sums[m]+=[np.square(pred-truth).sum(),crps.sum(dtype=np.float64),joint.sum(dtype=np.float64),marg.sum(dtype=np.float64)]
            if (i+1)%100==0:
                print(i+1,'paired blocks complete',flush=True)
    require(count==nrows,'Wrong number of queries')
    for m,(sq,c,j,a) in sums.items():
        result[m]=(math.sqrt(sq/(33*count)),c/(33*count),j/count,a/(33*count))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive',nargs='?',type=Path)
    ap.add_argument('--all',action='store_true',help='Read all 11 methods from the validation archive')
    args=ap.parse_args()
    t=table()
    if args.archive:
        r=aggregate(args.archive,list(t) if args.all else list(M))
        for m,rec in r.items():
            print(m,*rec)
            require(all(math.isclose(x,y,abs_tol=1e-7,rel_tol=1e-7) for x,y in zip(t[m],rec)),m+' scores differ')
        print('PASS. Prediction hashes, paired queries and recomputed scores agree.')
        differences(r)
    else:
        print('Reported validation rows only. No prediction archive read.')
        differences(t)
