"""Train the existing TCDSR body with a smaller social coefficient and one masked inner view."""
import sys,os,json,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT
sys.path.insert(0,str(ROOT/'core'))
import train as body
import model
from model import np,sp,torch,F
model.ROOT=OLD
DATA=list(model.PARAM.keys())
def settings():
    for d in DATA:
        reg,gamma,mu,steps=body.PARAM[d]
        body.PARAM[d]=(reg,gamma,.01*mu,steps)
def load_graph(d,inner):
    x,v,g,z=model.load(d)
    if inner:
        folder=ROOT/'features'/d
        keep=np.load(folder/'keep.npy')
        assert np.array_equal(keep,np.random.default_rng(122312).random(x.nnz)>=1./6)
        z=np.load(folder/'inner_user.npy')
        a,b=x.nonzero()
        def split(mask):
            return sp.csr_matrix((np.ones(mask.sum(),'f'),(a[mask],b[mask])),shape=x.shape)
        x,v=split(keep),split(~keep)
        assert x.getnnz(1).min()>0 and x.multiply(v).nnz==0 and np.isfinite(z).all()
    return x,v,g,z
def stem(d,seed,inner=False):
    return ROOT/'body'/('inner' if inner else 'full')/'runs'/f'{d}_paired_{seed}_0'
def fit_inner(d,seed):
    out=stem(d,seed,True)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.with_suffix('.json').exists():return
    # Exclude the pseudo-targets from both the graph and the user text.
    r=body.Run(load_graph(d,True),d,'paired',seed)
    report=r.verify()
    r.prepare()
    log=[]
    for e in range(1,61):
        terms=r.epoch(e)
        if e%10==0:log.append((e,terms))
    torch.save({k:v.cpu() for k,v in r.net.state_dict().items()},out.with_suffix('.pt'))
    out.with_suffix('.json').write_text(json.dumps(dict(d=d,seed=seed,epoch=60,history=log,probe=report,mu=r.mu)))
    print('inner',d,seed,flush=True)
def fit_full(d,seed):
    body.ROOT=ROOT/'body'/'full'
    out=stem(d,seed)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.with_suffix('.json').exists():return
    body.run(load_graph(d,False),d,'paired',seed)
