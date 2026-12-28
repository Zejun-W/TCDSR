"""TCDSR candidate-conditioned residual layer. No external retrieval lists or model inputs."""
from body import *
from sklearn.preprocessing import normalize
import gc
def on(a):return torch.as_tensor(a,device='cuda')
def tdir(d):return ROOT/'features'/d
def feature_dir(d):return ROOT/'features'/d/'messages'
def dense_half(a):
    out=torch.empty(a.shape,device='cuda',dtype=torch.float16)
    for i in range(0,a.shape[0],384):out[i:i+384].copy_(on(a[i:i+384].toarray()))
    return out
def rawprofiles(d,inner,x):
    folder=tdir(d)
    raw=sp.load_npz(folder/('inner_review.npz' if inner else 'review.npz')).tocsr()
    assert raw.shape[0]==x.nnz
    r,c=x.nonzero()
    def profile(idx,num):
        H=sp.csr_matrix((np.ones(x.nnz,'f'),(idx,np.arange(x.nnz))),shape=(num,x.nnz))
        S=H@raw
        return normalize(S,copy=False)
    a=profile(r,x.shape[0])
    b=profile(c,x.shape[1])
    if not inner:
        for h,tag in ((a,'user'),(b,'item')):
            diff=h-sp.load_npz(folder/(tag+'.npz'))
            assert not diff.nnz or np.abs(diff.data).max()<1.e-5
    return raw,a,b
def review_support(x,g,z,raw):
    # Dot the target user's own profile with the specific review left by a trusted user.
    # Never uses the target user's held-out review.
    r,c=g.nonzero()
    D=x.indptr[1:]-x.indptr[:-1]
    out=torch.zeros(x.shape,dtype=torch.float32,device='cuda')
    size=out.numel()
    wi=on(raw.indices)
    w=on(raw.data)
    p=on(raw.indptr.astype(np.int64))
    it=on(x.indices.astype(np.int64))
    for j in range(0,len(c),4096):
        k=c[j:j+4096]
        lens=D[k].astype('int64')
        s=lens.sum()
        start=np.repeat(x.indptr[k]-np.cumsum(lens)+lens,lens)
        rid=on(np.arange(s)+start)
        u=on(np.repeat(r[j:j+4096],lens).astype(np.int64))
        # Use the actual terms, never the full 50k-dimensional vector per review.
        for a,b in zip(rid.split(50000),u.split(50000)):
            n=p[a+1]-p[a]
            ids=torch.repeat_interleave(torch.arange(len(a),device='cuda'),n)
            where=(p[a]-n.cumsum(0)+n)[ids]+torch.arange(len(ids),device='cuda')
            val=(z[b[ids],wi[where]].float()*w[where])
            sums=torch.segment_reduce(val,reduce='sum',lengths=n)
            idx=b*x.shape[1]+it[a]
            out.view(-1).scatter_reduce_(0,idx,sums,reduce='amax')
    return out
def inside_pairs(x,y,d):
    # Keep all pseudo-positives and 63 uniform unobserved items for each.
    r,c=y.nonzero()
    rng=np.random.default_rng(12741)
    neg=rng.integers(0,x.shape[1],(len(c),63),dtype='int32')
    mask=(x+y).toarray().astype(bool)
    bad=mask[r[:,None],neg]
    while bad.any():
        neg[bad]=rng.integers(0,x.shape[1],bad.sum(),dtype='int32')
        bad=mask[r[:,None],neg]
    return np.c_[c,neg].astype('int64')+r.astype('int64')[:,None]*x.shape[1]
def dense_multiply(a,b):
    # Half inputs, single precision after each graph product.
    return (a@b.T).float()
def channels(d,inner):
    x,y,g,_=load_graph(d,inner)
    n,m=x.shape
    folder=feature_dir(d)
    folder.mkdir(exist_ok=True,parents=True)
    stage='masked' if inner else 'full'
    stamp=folder/(stage+'.json')
    if stamp.is_file():return
    t0=time.time()
    rw,U,I=rawprofiles(d,inner,x)
    print('profiles',d,stage,round(time.time()-t0,2),flush=True)
    entries=[]
    sel=None
    if inner:
        a=inside_pairs(x,y,d)
        np.save(folder/'trainpairs.npy',a)
        sel=on(a.ravel())
    def emit(key,f,scale=1.,center=False):
        assert f.shape==x.shape
        z=f.reshape(-1)[sel] if inner else f
        v=z if center else torch.log1p(z.clamp_min(0.)*scale)
        if not torch.isfinite(v).all():raise ValueError(key)
        if not inner:v=v.contiguous()
        np.save(folder/f'{stage}_{key}.npy',v.half().cpu().numpy())
        entries.append(key)
    X=on(x.toarray());G=on(g.toarray())
    du=X.sum(1,keepdim=True).clamp_min(1.)
    di=X.sum(0,keepdim=True).clamp_min(1.)
    dg=G.sum(1,keepdim=True).clamp_min(1.)
    emit('u_activity',du.expand(n,m))
    emit('i_pop',di.expand(n,m))
    emit('s_degree',dg.expand(n,m))
    emit('s_vote',G@X)
    emit('s_reverse',G.T@X)
    # Alternating graph messages in the original user-item graph.
    A=X/du.sqrt()/di.sqrt()
    B=A@A.T
    h3=B@A
    h5=B@h3
    emit('h3',h3,2.e4)
    emit('h5',h5,2.e4)
    emit('h7',B@h5,2.e4)
    emit('s_hop',G@h3/dg,2.e4)
    del A,B,h3,h5
    Uc=F.normalize(X,dim=1)
    C=Uc@Uc.T
    C.fill_diagonal_(0.)
    emit('u_cos',C@X,20.)
    emit('u_peak',C.pow(4)@X,1.e5)
    emit('s_common',(C*G)@X,200.)
    del Uc,C
    Ic=F.normalize(X,dim=0)
    C=Ic.T@Ic
    C.fill_diagonal_(0.)
    emit('i_cos',X@C,20.)
    emit('i_peak',X@C.pow(4),1.e5)
    # A two-step context and the repeat diffusion of that context.
    gram=X.T@X
    emit('i_co',X@gram)
    del gram,C,Ic
    torch.cuda.empty_cache()
    print('graph',d,stage,len(entries),round(time.time()-t0,2),flush=True)
    z=dense_half(U)
    w=dense_half(I)
    del U,I
    T=dense_multiply(z,w)
    emit('t_direct',T,200.)
    norm=(T-T.mean(0,keepdim=True)-T.mean(1,keepdim=True)+T.mean())
    emit('t_specific',norm,center=True)
    # Candidate context from the user's own history, with length normalization.
    item_sim=dense_multiply(w,w)
    emit('t_context',X@item_sim/du,200.)
    item_sim.fill_diagonal_(0.)
    emit('t_peak',X@item_sim.pow(4),1.e5)
    del item_sim,w,norm,T
    torch.cuda.empty_cache()
    T=dense_multiply(z,z)
    T.fill_diagonal_(0.)
    emit('t_neighbor',T.pow(3)@X,1.e4)
    emit('t_friend',(T*G)@X,200.)
    del T
    torch.cuda.empty_cache()
    vote=review_support(x,g,z,rw)
    emit('t_review',vote,200.)
    stamp.write_text(json.dumps(dict(features=entries,shape=[n,m],seconds=time.time()-t0,
         peak_MB=torch.cuda.max_memory_allocated()/1.e6,nonzero_friend_review=int((vote>0).sum())),indent=2))
    print(d,stage,len(entries),round(time.time()-t0,2),'seconds',flush=True)
