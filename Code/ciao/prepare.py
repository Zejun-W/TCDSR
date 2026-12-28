"""Make a validation/test partition from Ciao source files. Use a fresh copy of this directory per run."""
from pathlib import Path
import argparse,json,hashlib,os
from collections import Counter
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from profiles import features
P=Path(__file__).resolve().parent
F=P/'features/ciao';D=P/'data/ciao'
def pairs(fn):
 with fn.open(encoding='utf8') as file:
  for line in file:
   a=line.split('::::',7)
   if len(a)<7:continue
   u,i=a[0].strip(),a[1].strip()
   if u and i and i not in ('0','-1','null','None'):yield u,i,a[6]
def matrix(ij,shape):
 r,c=zip(*ij)
 x=sp.csr_matrix((np.ones(len(r),'f'),(r,c)),shape=shape)
 x.sort_indices()
 assert x.nnz==len(ij) and x.has_canonical_format
 return x
def key(x):
 return hashlib.sha256(np.column_stack(x.nonzero()).astype('<i8').tobytes()).hexdigest()
def prepare(raw):
 if (P/'body').exists() or (P/'prepared.json').exists():raise FileExistsError("Use a fresh directory to prevent mixing results.")
 rating=raw/'rating.txt';trust=raw/'trustnetwork.txt'
 edges={(u,i) for u,i,_ in pairs(rating)}
 while True:
  users=Counter(u for u,i in edges);items=Counter(i for u,i in edges)
  keep={(u,i) for u,i in edges if users[u]>=10 and items[i]>=5}
  if len(keep)==len(edges):break
  edges=keep
 uid={k:j for j,k in enumerate(sorted(users))};iid={k:j for j,k in enumerate(sorted(items))}
 n,m=len(uid),len(iid)
 print('after filtering',n,m,len(edges))
 assert n>=512 and m>40
 byuser=[[] for _ in uid]
 for u,i in sorted(edges):byuser[uid[u]].append(iid[i])
 rng=np.random.default_rng(20261225)
 parts=[[],[],[]]
 for a,history in enumerate(byuser):
  order=rng.permutation(history)
  k=len(order)//10
  for pool,ii in zip(parts,[order[2*k:],order[:k],order[k:2*k]]):
   pool.extend((a,i) for i in ii)
 X,V,Y=[matrix(o,(n,m)) for o in parts]
 assert not (X.multiply(Y).nnz or V.multiply(Y).nnz or X.multiply(V).nnz) and X.nnz+Y.nnz+V.nnz==len(edges)
 with trust.open(encoding='utf8') as f:
  rows=(s.strip().split('::::')[:2] for s in f)
  links={(uid[u],uid[v]) for v,u in rows if v in uid and u in uid and v!=u}
 G=matrix(links,(n,n))
 D.mkdir(parents=True,exist_ok=True);F.mkdir(parents=True,exist_ok=True)
 info=dict(users=n,items=m,total=len(edges),matrices={},views={})
 for k,x in zip(('train','val','test','social'),(X,V,Y,G)):
  sp.save_npz(D/(k+'.npz'),x)
  info['matrices'][k]=dict(nnz=x.nnz,coordinate_sha256=key(x))
 a,b=X.nonzero()
 idx={(u,i):r for r,(u,i) in enumerate(zip(a,b))}
 texts=['']*X.nnz
 for u,i,t in pairs(rating):
  loc=idx.get((uid.get(u),iid.get(i)))
  if loc is not None and not texts[loc]:texts[loc]=' '.join(t[:800].strip().lower().split())[:650]
 keep=np.random.default_rng(122312).random(X.nnz)>=1/6
 assert np.bincount(a[keep],minlength=n).min()>0
 np.save(F/'keep.npy',keep)
 for label,sel in [('masked',keep),('full',np.ones(X.nnz,dtype=bool))]:
  docs=[texts[j] for j in np.flatnonzero(sel)]
  z,zero=features(docs,a[sel],n)
  np.save(D/'user_clean.npy' if label=='full' else F/'inner_user.npy',z)
  vector=TfidfVectorizer(sublinear_tf=True,dtype=np.float32,lowercase=True,stop_words='english',ngram_range=(1,1),min_df=3,max_df=.5,max_features=50000,norm='l2',smooth_idf=True)
  raw_docs=vector.fit_transform(docs).tocsr()
  raw_docs.sort_indices()
  sp.save_npz(F/('review.npz' if label=='full' else 'inner_review.npz'),raw_docs,compressed=False)
  info['views'][label]=dict(documents=len(docs),vocabulary=raw_docs.shape[1],zero=int((raw_docs.getnnz(1)==0).sum()))
  if label=='full':
   for ids,num,tag in [(a,n,'user'),(b,m,'item')]:
    x=sp.csr_matrix((np.ones(len(a),'f'),(ids,np.arange(len(a)))),shape=(num,len(a)))
    sp.save_npz(F/(tag+'.npz'),normalize(x@raw_docs,copy=False))
 print(info)
 (P/'prepared.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('source',type=Path,help='Folder containing rating.txt and trustnetwork.txt')
 prepare(p.parse_args().source)
