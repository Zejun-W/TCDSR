from model import *
import time,json,argparse,os,sys,gc
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
class Run:
    def __init__(self,data,d,tag,seed,graphseed=0,bs=8192):
        assert tag in TAGS
        self.d,self.tag,self.seed,self.gs=d,tag,seed,graphseed
        x,self.v,g,z=data
        self.x,self.g,self.z=x,g,gpu(z)
        self.n,self.m=x.shape
        self.reg,self.gamma,self.mu,self.steps=PARAM[d]
        if tag in ['uniform','both']:self.gamma=1.
        torch.manual_seed(seed)
        self.net=TCDSR(self.n,self.m,self.steps).cuda()
        self.aux=tag not in ('id','text')
        self.uncond=tag in ['empty','both']
        self.mask=gpu(x.toarray().astype(bool))
        self.ui=normalized(sp.bmat([[None,x],[x.T,None]],format='csr'))
        self.rows,self.cols=[gpu(q.astype('int64')) for q in x.nonzero()]
        # Each row u selects the accounts v whose messages it receives.
        self.rel=lambda a:normalized(a.T.tocsr(),self.z,self.gamma)
        self.base=corrupt(g,.2,867530+graphseed,d=='yelp') if graphseed else g
        if self.aux:
            self.ref=self.rel(self.base)
            self.noisy=self.ref if tag=='self' else self.rel(corrupt(self.base,.10,seed+46289,d=='yelp'))
        self.bs=bs
        self.batch=torch.zeros(3,bs,dtype=torch.long,device='cuda')
        self.bw=torch.full((bs,),1/bs,device='cuda')
        self.q=gpu(np.arange(512))
        self.perm=gpu(np.random.default_rng(seed+912).permutation(self.n))
        self.lam=gpu(np.float32(.01))
        self.terms=torch.zeros(4,device='cuda')
        self.groups=[[p for k,p in self.net.named_parameters() if not k.startswith('rec.')]]
        if self.aux:self.groups.append(list(self.net.rec.parameters()))
        self.opts=[]
        self.lrs=[]
        for g,lr in zip(self.groups,[.005,.001]):
            rate=gpu(np.float32(lr))
            self.lrs.append(rate)
            self.opts.append(torch.optim.Adam(g,lr=rate,capturable=True,fused=True))
    def loss(self):
        net=self.net
        u,p=net.start(self.z,self.tag)
        h=net.collab(u,self.ui)
        r,a,b=self.batch.unbind()
        v,i,j=h[r],h[self.n+a],h[self.n+b]
        bpr=(F.softplus(-(v*(i-j)).sum(1))*self.bw).sum()
        reg=(((v.square()+i.square()+j.square()).sum(1))*self.bw).sum()*self.reg
        q=self.q
        align=aux=h.new_zeros(())
        if self.tag not in ['id','noalign']:
            logits=F.normalize(h[q],dim=1)@F.normalize(p[q].detach(),dim=1).T/.07
            align=(logits.logsumexp(1)-logits.diagonal()).mean()
        if self.aux:
            # The observed graph is a within-step reference; only the additional corrupted view is differentiated.
            with torch.no_grad():target=net.social(u,self.ref)[q]
            y=net.social(u,self.noisy)[q]
            rec=net.rec
            static=self.tag=='dae'
            t=torch.full_like(q,self.steps//2) if static else torch.randint(self.steps,(len(q),),device='cuda')
            mul=rec.alpha[t]
            noisy=mul.sqrt()*y+(1-mul).sqrt()*torch.randn_like(y)
            cond=p[self.perm[q]] if self.tag=='shuffle' else p[q]
            if self.uncond:cond=rec.null.expand_as(cond)
            drop=torch.rand((len(q),1),device='cuda')<.1
            cond=torch.where(drop,rec.null,cond)
            out=rec.predict(noisy,cond,t,static)
            aux=((out-target).square().mean(1)*(1.+(t.float()+1)/self.steps)).mean()
        self.terms.add_(torch.stack([bpr,reg,align,aux]).detach())
        return bpr+reg+self.lam*align+self.mu*aux
    def step(self):
        for opt in self.opts:opt.zero_grad(set_to_none=True)
        self.loss().backward()
        for opt in self.opts:opt.step()
    def prepare(self):
        net=self.net
        snap=[p.detach().clone() for p in net.parameters()]
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):self.step()
        with torch.no_grad():
            for p,v in zip(net.parameters(),snap):p.copy_(v)
            for opt in self.opts:
                for state in opt.state.values():
                    for v in state.values():v.zero_()
        torch.cuda.synchronize()
        torch.manual_seed(self.seed*19)
    def epoch(self,e):
        for lr,base in zip(self.lrs,[.005,.001]):lr.fill_(base*.985**(e-1))
        self.lam.fill_(.05*min(1.,e/5)*(.5+.5*math.cos(math.pi*max(0,e-25)/35)))
        self.terms.zero_()
        rng=torch.Generator(device='cuda').manual_seed(self.seed*500000+e)
        neg=torch.randint(self.m,(len(self.rows),),device='cuda',generator=rng)
        bad=torch.nonzero(self.mask[self.rows,neg]).ravel()
        while bad.numel():
            neg[bad]=torch.randint(self.m,(len(bad),),device='cuda',generator=rng)
            bad=bad[self.mask[self.rows[bad],neg[bad]]]
        order=torch.randperm(len(neg),device='cuda',generator=rng)
        batch=torch.stack([self.rows,self.cols,neg]).index_select(1,order)
        nb=math.ceil(len(neg)/self.bs)
        qs=torch.rand(nb,self.n,device='cuda',generator=rng).topk(512,1).indices
        self.bw.fill_(1/self.bs)
        for k,part in enumerate(batch.split(self.bs,1)):
            m=part.shape[1]
            self.batch[:,:m].copy_(part)
            if m<self.bs:
                self.bw[:m].fill_(1/m)
                self.bw[m:].zero_()
            self.q.copy_(qs[k])
            self.graph.replay()
        s=(self.terms/nb).tolist()
        assert all(map(math.isfinite,s)) and s[0]>0,s
        return s
    def verify(self):
        net=self.net
        net.eval()
        u,p=net.start(self.z,self.tag)
        h=net.collab(u,self.ui)
        bpr=F.softplus(-(h[:128]*(h[self.n:self.n+128]-h[-128:])).sum(1)).mean()
        assert all(t is None for t in torch.autograd.grad(bpr,list(net.soc.parameters())+list(net.rec.parameters()),allow_unused=True))
        report={'ranking_social_grad_path':False}
        if self.aux:
            q=self.q
            s=net.social(u,self.noisy)[q]
            c=p[q]
            rec=net.rec
            time=torch.arange(len(q),device='cuda')%self.steps
            y=rec(s,c,time)
            ig,sg,cg,gg,pg=torch.autograd.grad(y.square().mean(),[net.user,net.soc[0],c,rec.cond.weight,rec.input.weight])
            vals=[v.abs().max().item() for v in (ig,sg,cg,gg,pg)]
            gap=(y-rec(s,rec.null.expand_as(c),time)).abs().max().item()
            tgap=(y-rec(s,c,(time+1)%self.steps)).abs().max().item()
            assert min(vals+[gap,tgap])>0 and all(map(math.isfinite,vals+[gap,tgap]))
            report.update(probe_grads=vals,condition_gap=gap,timestep_gap=tgap)
        net.train()
        return report
def run(data,d,tag,seed,gid=0,smoke=False):
    out=ROOT/'runs'/f'{d}_{tag}_{seed}_{gid}'
    js=out.with_suffix('.json')
    if not smoke and js.exists():return
    start=time.monotonic()
    r=Run(data,d,tag,seed,gid)
    initial=r.verify()
    r.prepare()
    history=[]
    best=-1
    for epoch in range(1,(5 if smoke else 60)+1):
        losses=r.epoch(epoch)
        if epoch%5:continue
        top=rank(r.net,r.z,r.ui,tag,r.mask)
        score=validate(r.v,top)
        history.append([epoch,score]+losses)
        if score>best:
            best=score
            chosen=epoch
            topbest=top.copy()
            snapshot={k:v.detach().clone() for k,v in r.net.state_dict().items()}
    r.net.load_state_dict(snapshot)
    replay=rank(r.net,r.z,r.ui,tag,r.mask)
    discrepancy=int(np.count_nonzero(topbest!=replay))
    gap=abs(validate(r.v,replay)-best)
    if discrepancy:print("replay positions",discrepancy,"validation gap",gap,flush=True)
    assert gap<0.0001 and discrepancy<topbest.size*.005
    post=r.verify()
    result=dict(dataset=d,variant=tag,seed=seed,graph_seed=gid,best_val=best,epoch=chosen,history=history,initial=initial,selected=post,
                seconds=time.monotonic()-start,peak_MB=torch.cuda.max_memory_allocated()/1e6,replay_gap=gap,replay_positions=discrepancy)
    if not smoke:
        np.savez(out.with_suffix('.npz'),top=topbest)
        torch.save({k:v.cpu() for k,v in snapshot.items()},out.with_suffix('.pt'))
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2))
        tmp.replace(js)
    print(out.name,chosen,round(best,6),round(result['seconds'],2),round(result['peak_MB']),post if smoke else '',flush=True)
    del r
    gc.collect()
    torch.cuda.empty_cache()
