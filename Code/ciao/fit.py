"""Fit three pre-specified arms without opening the test labels."""
from pathlib import Path
import os,gc,json,sys,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'engine'))
import adapt as a, body,torch,numpy as np
plan=json.loads((P/'design.json').read_text())
def main():
 assert (P/'prepared.json').exists()
 if (P/'locked.json').exists():raise FileExistsError("Use a fresh directory.")
 d='ciao'
 assert a.SEEDS==plan['seeds'] and a.BUDGET==plan['epochs']
 body.settings()
 assert body.body.PARAM[d]==(.02,.4,.005,30)
 print('environment',torch.__version__,torch.cuda.get_device_name(),flush=True)
 for s in a.SEEDS:
  for fn in (body.fit_inner,body.fit_full):
   fn(d,s)
   gc.collect();torch.cuda.empty_cache()
 with torch.no_grad():
  for inner in [True,False]:a.channels(d,inner)
 gc.collect();torch.cuda.empty_cache()
 inside,keys=a.load_messages(d,True)
 idx=a.on(np.load(a.feature_dir(d)/'trainpairs.npy').ravel())
 outside,other=a.load_messages(d,False)
 assert keys==other and len(keys)==22 and keys[-7:]==['t_direct','t_specific','t_context','t_peak','t_neighbor','t_friend','t_review']
 val={t:[] for t in plan['arms']}
 for s in a.SEEDS:
  retain=a.latent(d,s,True,idx)
  full,mask,v=a.latent(d,s,False)
  for tag,features in plan['arms'].items():
   dest=P/'scores'/tag/str(s)
   dest.mkdir(parents=True,exist_ok=True)
   flags=[1]*15+[int(j in features) for j in range(1,8)]
   names=['keep_'+k if flag else k for flag,k in zip(flags,keys)]
   net,snaps=a.train_one(inside,names,retain,s,'remove_local_text',a.BUDGET)
   log={}
   for e,params in snaps.items():
    assert params['keep'].tolist()==flags
    net.load_state_dict(params)
    top=a.predict(net,full,outside,mask)
    log[str(e)]=float(a.model.validate(v,top))
    np.savez_compressed(dest/f'ep{e}.npz',top=top)
    torch.save(params,dest/f'ep{e}.pt')
   val[tag].append(log)
   (dest/'dev.json').write_text(json.dumps(log,indent=2))
   print(s,tag,log,flush=True)
  del full,retain,mask
 locks={}
 for tag in val:
  avg={str(e):float(np.mean([v[str(e)] for v in val[tag]])) for e in a.BUDGET}
  locks[tag]=dict(epoch=int(max(avg,key=avg.get)),validation=avg)
 (P/'locked.json').write_text(json.dumps(locks,indent=2))
 print('locked',locks,flush=True)
if __name__=='__main__':main()
