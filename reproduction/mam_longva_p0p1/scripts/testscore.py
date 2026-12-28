from testcommon import *
from fast_frc import candidate_frc
from framework.metrics import compute_s_mse,compute_FRVar
from framework.metrics.TLCC import _func as lag
from scipy.optimize import linear_sum_assignment
gpu=not sys.argv[1].startswith('cpu')
if gpu:from vgpu import frd
else:from tcpu import cpu
assert len(rows(C/'test_gt.csv'))==1250
basepred=baseline()
def one(i,stage):
 t0=time.time();key=src[i]['id'];n=int(src[i]['frames']);k=int(ref[key]['gt_count']);g=getgt(i).numpy()
 dup={};uni=[];indices={};cache={};ps={}
 def add(tag,v):
  ps[tag]=v
  h=[]
  for x in v:
   token=hashlib.blake2b(x.numpy().tobytes(),digest_size=16).digest()
   if token in dup:assert torch.equal(uni[dup[token]],x)
   else:dup[token]=len(uni);uni.append(x)
   h.append(dup[token])
  indices[tag]=h
 if stage=='main':
  add('Baseline',basepred[key]);add('Full',adjust.apply(getraw(i),locked('Full')))
 elif stage=='loss':
  raw=getraw(i);old=js(B/f't_main/{i}.json')
  for m in ('E03','E04','E05'):add(m,adjust.apply(raw,locked(m)))
  for q,index in enumerate(indices['E03']):
   if n<=750 or q==0:cache[index]=(old['anchor_d'] if n>750 else old['short_d'][q],old['Full']['ccc'][q])
 elif stage=='seeds':
  old=js(B/f't_main/{i}.json')
  for s in (2,3):
   z=load(B/f'test{s}/{i}.pt');assert z['id']==key and z['s']==s
   add(f'Baseline{s}',z['b']);add(f'Full{s}',z['x'])
   for name,u in [('Baseline',basepred[key]),('Full',adjust.apply(getraw(i),locked('Full')))]:
    token=indices[f'{name}{s}'][0]
    if torch.equal(uni[token],u[0]):cache[token]=(old['base_d' if name=='Baseline' else 'anchor_d'],old[name]['ccc'][0])
 else:raise ValueError(stage)
 ids0=[j for j in range(len(uni)) if j not in cache]
 dmat=np.empty((len(uni),k));ccc=np.empty(len(uni))
 for j,(d,c) in cache.items():dmat[j]=d;ccc[j]=c
 if ids0:
  preds=torch.stack([uni[j] for j in ids0]).numpy()
  ccc[ids0]=candidate_frc(g,preds)
  step=max(1,min(35,24000000//(k*n))) if gpu else len(ids0)
  for start in range(0,len(ids0),step):
   sub=ids0[start:start+step];xx=preds[start:start+step]
   dmat[sub]=frd(xx,g) if gpu else cpu(xx,g)
 assert np.isfinite(dmat).all() and np.isfinite(ccc).all()
 result=dict(id=key,n=n,k=k,device=sys.argv[1],dtw=k*len(ids0),stage=stage)
 for m,h in indices.items():
  dd=dmat[h];v=ps[m];c=ccc[h];md=dd.min(1)
  r=dict(FRC=c.sum(),FRD=md.sum(),FRDiv=float(compute_s_mse([v])),FRVar=float(compute_FRVar([v])),ccc=c.tolist(),minFRD=md.tolist())
  if stage=='main':
   prefix='baseline' if m=='Baseline' else 'longva_q9'
   for metric in ('FRC','FRD','FRDiv','FRVar'):
    err=abs(float(ref[key][prefix+'_'+metric])-r[metric])
    assert err<1e-5,(key,m,metric,err)
   r.update(cover=dd.min(0).mean(),gt_min=dd.min(0).tolist(),distinct=len(set(dd.argmin(1))),hung=dd[linear_sum_assignment(dd)].mean(),FRSyn=float(ref[key][prefix+'_FRSyn']))
   result['base_d' if m=='Baseline' else 'anchor_d']=dd[0].tolist()
   if n<=750:result['short_d']=dd.tolist()
  elif stage=='loss':r['FRSyn']=float(ref[key]['linear_FRSyn'])
  else:
   xx=torch.from_numpy(np.load(D/'test/facial-attributes'/(key+'.npy')).astype('f')).reshape(-1,25)
   with np.errstate(all='ignore'):
    r['FRSyn']=49 if any(torch.any(z[:,:15].amax(0)==z[:,:15].amin(0)) for z in (v[0],xx)) else float(lag(v,xx))
  result[m]=r
 result['seconds']=time.time()-t0
 return result
order=sorted(range(1250),key=lambda i:int(src[i]['frames'])**2*int(ref[src[i]['id']]['gt_count']),reverse=True)
for stage in sys.argv[2:]:
 if stage=='loss':
  for m in ['E03','E04','E05']:locked(m)
 if stage=='seeds':
  for m,s in [('E09',2),('E10',3)]:
   z=js(B/f'test{s}/complete.json');assert sha(Path(locked(m)+'.pt'))==z['cal'] and z['gen']==sha(ck(s))
 d=B/('t_'+stage);d.mkdir(exist_ok=True)
 if (d/'complete').exists():continue
 while True:
  pending=0
  for i in ([0,1,14]+order):
   p=d/f'{i}.json'
   if p.exists():continue
   pending+=1
   if stage!='main' and not (B/f't_main/{i}.json').exists():continue
   with (d/f'{i}.lock').open('a') as lk:
    try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if p.exists():continue
    r=one(i,stage);save(p,r)
    if i%40==0:print(stage,i,r['seconds'])
  if not pending:break
  time.sleep(4)
 text(d/'complete','1250')
