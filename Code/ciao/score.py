"""Independently score top-40 files. Test labels are only opened after all selection checks."""
import numpy as np,scipy.sparse as sp, json,csv,statistics as st,itertools
from pathlib import Path
P=Path(__file__).resolve().parent
def data(k):return sp.load_npz(P/'data/ciao'/(k+'.npz')).tocsr()
def js(name):return json.loads((P/name).read_text())
def write(name,rs):
 with (P/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
lock=js('locked.json')
plan=js('design.json')
X=data('train');V=data('val');n,m=X.shape
def scores(y,arm,seed,e):
 a=np.load(P/'scores'/arm/str(seed)/f'ep{e}.npz',allow_pickle=False)['top']
 assert a.shape==(n,40) and a.min()>=0 and a.max()<m and np.all(np.diff(np.sort(a,axis=1),axis=1)>0)
 u=np.repeat(np.arange(n),40)
 assert not np.asarray(X[u,a.ravel()]).any()
 hit=np.asarray(y[u,a.ravel()]).reshape(n,40)[:,:20].astype('d')
 degree=np.diff(y.indptr)
 assert degree.min()>0
 w=1/np.log2(np.arange(2,22))
 return dict(N20=float(np.mean((hit@w)/w.cumsum()[np.minimum(degree,20)-1])),R20=float(np.mean(hit.sum(1)/degree)))
seeds=plan['seeds']
dev=[];test=[];summary={}
for arm in plan['arms']:
 means={}
 for e in plan['epochs']:
  vals=[scores(V,arm,s,e)['N20'] for s in seeds]
  for s,val in zip(seeds,vals):
   assert abs(js(f'scores/{arm}/{s}/dev.json')[str(e)]-val)<1e-10
   dev.append(dict(arm=arm,seed=s,epoch=e,val_N20=val))
  means[e]=st.mean(vals)
 assert max(means,key=means.get)==lock[arm]['epoch']
write('validation.csv',dev)
Y=data('test')
assert not X.multiply(Y).nnz and not V.multiply(Y).nnz
for arm in plan['arms']:
 e=lock[arm]['epoch']
 for s in seeds:test.append(dict(arm=arm,seed=s,epoch=e,**scores(Y,arm,s,e)))
 summary[arm]=dict(epoch=e)
 for k in ('N20','R20'):
  y=[r[k] for r in test if r['arm']==arm]
  summary[arm][k]=st.mean(y);summary[arm][k+'_sd']=st.stdev(y)
for a,b in plan['contrasts']:
 diff=[x['N20']-y['N20'] for x,y in zip([r for r in test if r['arm']==a],[r for r in test if r['arm']==b])]
 p=sum(abs(sum(x*y for x,y in zip(diff,s)))+1e-14>=abs(sum(diff)) for s in itertools.product((-1,1),repeat=5))/32
 summary[a+'-'+b]=dict(absolute=st.mean(diff),sd=st.stdev(diff),relative_pct=100*(summary[a]['N20']/summary[b]['N20']-1),wins=sum(x>0 for x in diff),p=p)
write('test_scores.csv',test)
(P/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))

