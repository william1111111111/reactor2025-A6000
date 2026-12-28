from base import *
from concurrent.futures import ThreadPoolExecutor
src=ids('test');net=model(1)
def read(a):return fw.inputs(D/'test',Path(a['id']+'.npy'),fw.CHECKPOINTS)
with ThreadPoolExecutor(6) as pool:streams=list(pool.map(read,src))
def f(name,x):
 if name=='Baseline':return fw.predict(net,x)
 raw=pr.fuse(net,x)
 if name=='Linear':cache.append(raw)
 return adjust.apply(raw,'linear' if name=='Linear' else 'epoch6')
for run in range(3):
 for name in ['Baseline','Linear','Full']:
  path=C/f'timing_{name}{run}.json'
  if path.exists():continue
  cache=[];torch.cuda.empty_cache()
  for i in [0,14,40]:f(name,streams[i])
  cache.clear();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
  out=[f(name,x) for x in streams]
  torch.cuda.synchronize();dt=time.perf_counter()-start
  v=dict(split='test',seed=1,config=name,run=run+1,n=len(src),seconds=dt,ms_input=1000*dt/len(src),allocated_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,gpu=torch.cuda.get_device_name(),index=os.getenv('CUDA_VISIBLE_DEVICES'))
  print(v)
  for i,(z,a) in enumerate(zip(out,src)):
   assert z.shape==(10,int(a['frames']),25) and torch.isfinite(z).all()
   if run==0 and name=='Linear':dump(B/'test1'/f'{i}.pt',dict(id=a['id'],x=cache[i],n=int(a['frames']),s=1))
   if run==0 and name!='Baseline' and (B/f'test1/{i}.pt').exists():
    assert torch.equal(z,adjust.apply(load(B/f'test1/{i}.pt')['x'],'linear' if name=='Linear' else 'epoch6'))
  del out
  save(path,v)
save(C/'timing.json',[js(p) for p in sorted(C.glob('timing_*.json'))])
