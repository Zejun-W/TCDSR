"""TCDSR. Fit a text-conditioned residual in the score function on a masked training graph.
Each active layer is evaluated for every catalog item. Only training, inner mask and validation inputs.
"""
from messages import *
import argparse
from torch import nn
SEEDS=list(range(2024,2029))
BUDGET=[4,10,20,35,55]
TAGS=['new','remove_local_text']
def rank(z,mask):
    s=z.masked_fill(mask,-torch.inf)
    vals,ix=s.topk(41,1)
    ties=(vals[:,1:]==vals[:,:-1]).any(1)
    if ties.any():
        ix[ties]=torch.argsort(s[ties],descending=True,stable=True)[:,:41]
    out=ix[:,:40]
    assert not mask.gather(1,out).any()
    return out.int().cpu().numpy()
@torch.no_grad()
def latent(d,seed,inner,idx=None):
    x,v,g,z=load_graph(d,inner)
    n,m=x.shape
    net=model.TCDSR(n,m,model.PARAM[d][-1]).cuda()
    net.load_state_dict(torch.load(stem(d,seed,inner).with_suffix('.pt'),map_location='cpu',weights_only=True))
    a=model.normalized(sp.bmat([[None,x],[x.T,None]],format='csr'))
    zz=on(z)
    mask=on(x.toarray().astype(bool))
    net.eval()
    u,i=net.ranking(zz,a,'paired')
    s=u@i.T
    # User-wise centering and positive scaling do not alter within-user order.
    sd,mu=torch.std_mean(s,dim=1,unbiased=False,keepdim=True)
    s.sub_(mu).div_(sd.clamp_min(1.e-6))
    if inner:return s.view(-1)[idx]
    replay=rank(s,mask)
    top=np.load(stem(d,seed).with_suffix('.npz'))['top']
    val=model.validate(v,top)
    assert abs(val-model.validate(v,replay))<1.e-4 and (replay!=top).mean()<.005
    return s,mask,v
def load_messages(d,inner):
    folder=feature_dir(d)
    mode='masked' if inner else 'full'
    meta=json.loads((folder/(mode+'.json')).read_text())
    names=meta['features']
    Z=None
    for j,k in enumerate(names):
        a=np.load(folder/f'{mode}_{k}.npy',allow_pickle=False)
        if j==0:Z=torch.empty((len(names),a.size),device='cuda',dtype=torch.half)
        Z[j].copy_(torch.from_numpy(a.reshape(-1)))
        del a
    return Z,names
class Residual(nn.Module):
    def __init__(self,dim,sd,mu,keep):
        super().__init__()
        self.register_buffer('sd',sd)
        self.register_buffer('mu',mu)
        self.register_buffer('keep',keep)
        self.f=nn.Sequential(nn.Linear(dim+1,48),nn.SiLU(),nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))
    def forward(self,h,z):
        # Normalization constants come from sampled inner negatives only.
        norm=((z-self.mu)/self.sd).clamp(-5,7)*self.keep
        return h*.50+self.f(torch.cat([h.unsqueeze(-1),norm],-1)).squeeze(-1)
def train_one(Z,names,signal,seed,tag,steps):
    torch.manual_seed(seed+979)
    x=Z.T.float().contiguous().view(-1,64,len(names))
    h=signal.view(-1,64)
    sd,mu=torch.std_mean(x[:,1:].reshape(-1,len(names)),dim=0,unbiased=False)
    sd=sd.clamp_min(.0001)
    keep=on(np.asarray([int(not (tag=='remove_local_text' and f.startswith('t_'))) for f in names],'f'))
    net=Residual(len(names),sd,mu,keep).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.025)
    gen=torch.Generator(device='cuda').manual_seed(seed+78)
    snaps={}
    for e in range(1,max(steps)+1):
        net.train()
        for ix in torch.randperm(len(x),device='cuda',generator=gen).split(1024):
            opt.zero_grad(set_to_none=True)
            score=net(h[ix],x[ix])
            loss=(score.logsumexp(1)-score[:,0]).mean()
            loss.backward()
            opt.step()
        if e in steps:
            assert torch.isfinite(loss)
            snaps[e]={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    return net,snaps
@torch.no_grad()
def predict(net,signal,features,mask):
    net.eval()
    n,m=signal.shape
    out=torch.empty((n,40),dtype=torch.int32)
    for u in range(0,n,192):
        seg=slice(u,min(u+192,n))
        z=features[:,u*m:(u+192)*m].T.float().contiguous().reshape(-1,m,features.shape[0])
        s=net(signal[seg],z)
        out[seg]=torch.from_numpy(rank(s,mask[seg]))
    return out.numpy()
