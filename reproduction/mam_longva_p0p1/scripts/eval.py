from base import *
import zipfile
from fast_frc import candidate_frc
from framework.metrics import compute_s_mse,compute_FRVar
from framework.metrics.TLCC import _func as official
from tcpu import cpu
from scipy.optimize import linear_sum_assignment
gpu=not sys.argv[1].startswith('cpu')
if gpu:from vgpu import frd
def calc(p,y):
 if not gpu:return cpu(p,y)
 k=max(1,3500000//p.shape[1])
 return np.concatenate([frd(p,y[i:i+k]) for i in range(0,len(y),k)],1)
maps={1:['E03','E04','E05'],2:['E09'],3:['E10']}
src=ids('val');ref={r['id']:r for r in rows(F/'scored_epoch6.csv')}
archive={s:zipfile.ZipFile(folder(s)/'all_session/rows.zip') for s in [2,3]}
def one(i,s,ms):
 key=src[i]['id'];n=int(src[i]['frames'])
 a=load(B/f'val{s}/{i}.pt');assert (a['id'],a['s'],a['n'])==(key,s,n)
 x=a['x'];k=int(ref[key]['gt_count'])
 h=hist(i) if s==1 else json.loads(archive[s].read(f'{i:04d}.json'))
 assert h['clip_id']==key and h['gt_count']==k
 r=dict(id=key,n=n,k=k,seed=s,device=sys.argv[1],metrics={})
 if n<=750:
  for m in ms:r['metrics'][m]=dict(FRC=h['FRC'],FRD=h['exact_FRD'],FRDiv=h['FRDiv'],FRVar=h['FRVar'])
  r.update(qccc=h['per_query_best_CCC'],qfrd=h['per_query_min_FRD'],cover=h['mean_GT_to_set_FRD'],distinct=h['distinct_nearest_targets'],hung=h['mean_Hungarian_pair_FRD'],dtw=0,blocks=0)
 else:
  y=gt(i,key).numpy();assert y.shape==(k,n,25)
  ps=[adjust.apply(x,str(p.resolve())) for p in ms.values()]
  assert all(torch.equal(t[0],ps[0][0]) and torch.isfinite(t).all() for t in ps)
  p=torch.cat([ps[0][:1]]+[t[1:] for t in ps]).numpy()
  c=candidate_frc(y,p)
  costs=[]
  step=28 if gpu else len(p)
  for j in range(0,len(p),step):
   u=p[j:j+step]
   costs.append(calc(u,y))
  dist=np.concatenate(costs);assert dist.shape==(len(p),k)
  for j,m in enumerate(ms):
   z=[0]+list(range(1+9*j,10+9*j));d=dist[z];t=ps[j]
   r['metrics'][m]=dict(FRC=float(c[z].sum()),FRD=float(d.min(1).sum()),FRDiv=float(compute_s_mse([t])),FRVar=float(compute_FRVar([t])))
   if m=='Full':
    for metric,v in r['metrics'][m].items():assert abs(v-float(ref[key][metric]))<1e-5,(key,v,metric)
    r.update(qccc=c[z].tolist(),qfrd=d.min(1).tolist(),cover=float(d.min(0).mean()),distinct=len(set(d.argmin(1))),hung=float(d[linear_sum_assignment(d)].mean()),gt_min=d.min(0).tolist())
  r.update(dtw=len(p)*k,blocks=len(costs))
 return r
def ready(s):
 if not (B/f'val{s}/complete.json').exists() or not all((B/m/'done.json').exists() for m in maps[s]):return
 ms={f'{m}_{e}':B/m/f'epoch{e}' for m in maps[s] for e in (2,4,6)}
 return ms
while True:
 todo=False;worked=False
 for s in [1,2,3]:
  d=B/f'scores{s}';d.mkdir(exist_ok=True)
  if (d/'complete').exists():continue
  todo=True;ms=ready(s)
  if not ms:continue
  order=sorted(range(1142),key=lambda i:int(src[i]['frames'])**2*int(ref[src[i]['id']]['gt_count']),reverse=True)
  for i in order:
   path=d/f'{i}.json'
   if path.exists():continue
   with (d/f'{i}.lock').open('a') as f:
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if path.exists():continue
    t=time.time();result=one(i,s,ms);result['seconds']=time.time()-t;save(path,result)
    worked=True
    if i%40==0:print(s,i,result['seconds'])
  if all((d/f'{i}.json').exists() for i in order):text(d/'complete','1142')
 if not todo:break
 if not worked:time.sleep(8)
