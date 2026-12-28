from testcommon import *
from concurrent.futures import ThreadPoolExecutor
s=int(sys.argv[1]);assert s in (2,3)
m='E09' if s==2 else 'E10'
mode=locked(m);net=model(s);d=B/f'test{s}'
d.mkdir(exist_ok=True)
tag=dict(gen=sha(ck(s)),cal=sha(Path(mode+'.pt')),split='test',ids=sha(C/'test.csv'),config=m)
if (d/'meta.json').exists():assert js(d/'meta.json')==tag
else:save(d/'meta.json',tag)
def read(i):
 if (d/f'{i}.pt').exists():
  a=load(d/f'{i}.pt')
  assert a['id']==src[i]['id'] and torch.isfinite(a['x']).all() and a['s']==s
  return None
 return fw.inputs(D/'test',Path(src[i]['id']+'.npy'),fw.CHECKPOINTS)
with ThreadPoolExecutor(4) as ex:
 for i,x in enumerate(ex.map(read,range(1250))):
  if x is None:continue
  n=int(src[i]['frames'])
  b=fw.predict(net,x)
  raw=pr.fuse(net,x) if n>750 else b
  f=adjust.apply(raw,mode)
  assert b.shape==f.shape==(10,n,25) and torch.isfinite(b).all() and torch.isfinite(f).all()
  assert torch.equal(raw[0,:,15:],f[0,:,15:]) and torch.equal(raw[0,:,:15].round(),f[0,:,:15])
  if n<=750:assert torch.equal(b,f)
  dump(d/f'{i}.pt',dict(id=src[i]['id'],s=s,n=n,x=f,b=b))
  if i%100==0:print(i)
save(d/'complete.json',tag)
