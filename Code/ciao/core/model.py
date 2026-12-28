"""TCDSR controlled rebuild. social[u,v] means u trusts v. normalized() expects source by destination, so train.py passes social.T."""
from pathlib import Path
import numpy as np, scipy.sparse as sp, torch, math
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
PARAM={'ciao':(.02,.4,.5,30),'epinions':(.01,.8,1.,20),'yelp':(.003,.05,1.,20)}
TAGS='id text self paired dae uniform empty both shuffle nogate noalign'.split()
def load(d):
    p=ROOT/'data'/d
    x,v,g=[sp.load_npz(p/(k+'.npz')).tocsr().astype('f') for k in ['train','val','social']]
    for a in [x,v,g]:
        a.sort_indices()
        assert a.has_canonical_format and np.all(a.data==1)
    z=np.load(p/('user_clean.npy' if d=='ciao' else 'user.npy'),allow_pickle=False).astype('f')
    assert not x.multiply(v).nnz and not g.diagonal().any() and z.shape==(x.shape[0],1024)
    assert np.isfinite(z).all() and g.shape==(x.shape[0],x.shape[0])
    return x,v,g,z
def corrupt(a,frac,seed,sym):
    if frac==0:return a
    n=a.shape[0]
    assert not sym or (a!=a.T).nnz==0
    rng=np.random.default_rng(seed)
    count=round(frac*a.nnz/(2 if sym else 1))
    while True:
        i,j=rng.integers(n,size=(2,int(count*1.3)+120))
        if sym:i,j=np.minimum(i,j),np.maximum(i,j)
        keep=(i!=j)&(np.asarray(a[i,j]).reshape(-1)==0)
        idx=np.unique((i*n+j)[keep])
        if len(idx)>=count:break
    q=rng.choice(idx,count,False)
    b=sp.csr_matrix((np.ones(count,'f'),(q//n,q%n)),shape=a.shape)
    if sym:b=b+b.T
    out=(a+b).tocsr()
    assert out.nnz==a.nnz+count*(1+int(sym))
    return out
def gpu(x):
    return torch.as_tensor(x,device='cuda')
def csr(a):
    a=a.tocsr()
    a.sort_indices()
    return torch.sparse_csr_tensor(gpu(a.indptr),gpu(a.indices),gpu(a.data.astype('f')),size=a.shape,device='cuda')
def normalized(a,z=None,gamma=1.):
    r,c=a.nonzero()
    weights=(np.maximum(1,a.getnnz(1))[r]*np.maximum(1,a.getnnz(0))[c])**(-.5)
    if gamma<1.:
        w=[]
        for q in range(0,len(r),16384):
            h=slice(q,q+16384)
            w.append((z[r[h]]*z[c[h]]).sum(1).clamp(0,1))
        weights=weights*(gamma+(1.-gamma)*torch.cat(w).cpu().numpy())
    b=sp.csr_matrix((weights.astype('f'),(c,r)),shape=a.T.shape)
    return (csr(b),csr(b.T)) if z is not None else (csr(b),csr(b))
class Prop(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,a,b):
        ctx.adj=b
        return torch.sparse.mm(a,x)
    @staticmethod
    def backward(ctx,v):
        return torch.sparse.mm(ctx.adj,v.contiguous()),None,None
def aggregate(x,a):return F.leaky_relu(Prop.apply(x,*a),.5)
class Recover(nn.Module):
    """Timestep and semantic modulation. Neither product branch starts at zero."""
    def __init__(self,steps):
        super().__init__()
        self.input=nn.Linear(64,128)
        self.cond=nn.Linear(80,256)
        self.out=nn.Linear(128,64)
        t=torch.arange(steps).float()[:,None]
        phase=t*torch.exp(-math.log(10000.)*torch.arange(8)/8.)
        self.register_buffer('time',torch.cat([phase.cos(),phase.sin()],1))
        self.register_buffer('alpha',(1.-torch.linspace(.0001,.01,steps)).cumprod(0).unsqueeze(1))
        self.null=nn.Parameter(torch.randn(1,64)*.01)
    def forward(self,x,p,t,static=False):
        time=torch.zeros_like(self.time[t]) if static else self.time[t]
        a,b=self.cond(torch.cat([p,time],1)).chunk(2,1)
        return self.out(torch.tanh(self.input(x)+a*torch.sigmoid(b)))
    def predict(self,x,p,t,static=False):
        if static:return self(x,p,t,True)
        y=self(x,p,t)
        h=self(x,self.null.expand_as(p),t)
        return h+1.5*(y-h)
class TCDSR(nn.Module):
    def __init__(self,n,m,steps):
        super().__init__()
        self.n=n
        self.user=nn.Parameter(nn.init.xavier_uniform_(torch.empty(n,64)))
        self.item=nn.Parameter(nn.init.xavier_uniform_(torch.empty(m,64)))
        self.ui=nn.ParameterList([nn.Parameter(nn.init.xavier_uniform_(torch.empty(64,64))) for _ in range(4)])
        self.soc=nn.ParameterList([nn.Parameter(nn.init.xavier_uniform_(torch.empty(64,64))) for _ in range(2)])
        self.proj=nn.Sequential(nn.Linear(1024,64),nn.LayerNorm(64),nn.LeakyReLU(.2),nn.Dropout(.1),nn.Linear(64,64),nn.LayerNorm(64))
        self.gate=nn.Sequential(nn.Linear(128,64),nn.LeakyReLU(.2),nn.Linear(64,64),nn.Sigmoid())
        nn.init.constant_(self.gate[2].bias,-2.)
        self.rec=Recover(steps)
    def start(self,z,tag):
        if tag=='id':return self.user,None
        p=self.proj(z)
        u=self.user if tag=='nogate' else self.user+p*self.gate(torch.cat([self.user,p],1))
        return u,p
    def collab(self,u,a):
        x=torch.cat([u,self.item])
        h=x
        for i in [0,2]:
            x=aggregate(torch.cat([x[:self.n]@self.ui[i],x[self.n:]@self.ui[i+1]]),a)
            h=h+F.normalize(x,dim=1)
        return h
    def social(self,u,a):
        x=h=u
        for w in self.soc:
            x=aggregate(x@w,a)
            h=h+F.normalize(x,dim=1)
        return h
    def ranking(self,z,a,tag):
        # There is no social graph or denoiser in this inference path.
        u,_=self.start(z,tag)
        h=self.collab(u,a)
        return h[:self.n],h[self.n:]
def rank(net,z,a,tag,mask):
    with torch.no_grad():
        net.eval()
        u,i=net.ranking(z,a,tag)
        scores=(u@i.T).masked_fill_(mask,-torch.inf)
        indices=scores.topk(41,1).indices
        values=scores.gather(1,indices)
        # Enforce item-index order on exact ties, including at the cutoff.
        ties=(values[:,1:]==values[:,:-1]).any(1).nonzero().flatten()
        if len(ties):indices[ties]=torch.argsort(scores[ties],descending=True,stable=True)[:,:41]
        out=indices[:,:40]
        assert not mask.gather(1,out).any()
        net.train()
        return out.int().cpu().numpy()
def validate(y,top):
    k=20
    hit=np.asarray(y[np.repeat(np.arange(y.shape[0]),k),top[:,:k].reshape(-1)]).reshape(-1,k)
    den=np.minimum(y.getnnz(1),k)
    w=1/np.log2(np.arange(2,k+2))
    valid=den>0
    return float(((hit*w).sum(1)[valid]/w.cumsum()[den[valid]-1]).mean())



