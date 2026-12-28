from base import *
from concurrent.futures import ThreadPoolExecutor
from fast_frc import candidate_frc
s=int(sys.argv[1]);split=sys.argv[2];d=B/f'{split}{s}'
d.mkdir(exist_ok=True)
start=time.time();net=model(s);torch.cuda.reset_peak_memory_stats()
items=ids(split);dest=d/'meta.json'
tag=dict(generator=sha(ck(s)),split=split,seed=s,ids=sha(C/f'{split}.csv'),fusion=sha(L/'predict.py'))
if dest.exists():assert js(dest)==tag
else:save(dest,tag)
ref=rows(F/'train_ids.csv')
if split=='train':
 todo=[(int(i),z['id'],int(z['frames'])) for i,z in enumerate(items) if int(z['frames'])>750 and np.load(D/split/'facial-attributes'/('listener' if z['id'].startswith('speaker/') else 'speaker')/(z['id'].split('/',1)[1]+'.npy'),mmap_mode='r').size//25>750]
 assert [[str(i),k+'.npy',str(n)] for i,k,n in todo]==list(csv.reader((F/'train_ids.csv').open()))
else:todo=[(i,z['id'],int(z['frames'])) for i,z in enumerate(items)]
def read(t):
 i,key,n=t;p=d/f'{i}.pt'
 if p.exists():
  a=load(p);assert a['id']==key and a['n']==n and a['s']==s and torch.isfinite(a['x']).all()
  assert a['x'].shape==((9,512,25) if split=='train' else (10,n,25))
  if split=='train':assert a['y'].shape==(1,512,25) and torch.isfinite(a['y']).all()
  return None
 path=Path(key+'.npy')
 streams=fw.inputs(D/split,path,fw.CHECKPOINTS)
 return streams
count=0
with ThreadPoolExecutor(5) as pool:
 for j,((i,key,n),streams) in enumerate(zip(todo,pool.map(read,todo))):
  if streams is None:continue
  pred=pr.fuse(net,streams)
  assert pred.shape==(10,n,25) and torch.isfinite(pred).all()
  a=dict(id=key,n=n,s=s)
  if split=='train':
   role,sess,name=key.split('/')
   y=fw._read(D/split/'facial-attributes'/('listener' if role=='speaker' else 'speaker')/sess/(name+'.npy'),25)
   if len(y)!=n:y=torch.nn.functional.interpolate(y.T[None],size=n,mode='linear',align_corners=False)[0].T
   ix=torch.linspace(0,n-1,512).round().long()
   a.update(x=pred[1:,ix],y=y[None,ix])
  else:
   a.update(x=pred)
   if j in (0,1,14):
    g=gt(i,key)
    if s==1:
     yy=adjust.apply(pred,str((F/'epoch6').resolve()))
     expected=float(next(r['FRC'] for r in rows(F/'scored_epoch6.csv') if r['id']==key))
     assert abs(candidate_frc(g.numpy(),yy.numpy()).sum()-expected)<1e-6
    print('probe',i,key,n,flush=True)
  dump(d/f'{i}.pt',a);count+=1
  if j%200==0:print(j,time.time()-start,flush=True)
torch.cuda.synchronize()
save(d/'complete.json',tag|dict(n=len(todo),new=count,seconds=time.time()-start,allocated=torch.cuda.max_memory_allocated()/2**30,reserved=torch.cuda.max_memory_reserved()/2**30))
