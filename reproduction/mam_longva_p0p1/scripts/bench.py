from base import *
import vcpu,tcpu
rng=np.random.default_rng(15)
for n in [193,556,2551]:
 p=rng.random((13,n,25),dtype='f');y=rng.random((17,n,25),dtype='f')
 for u in [0,1]:
  if u:
   for x in [p,y]:x[:,:,:15]=x[:,:,:15].round()
  out=[]
  for lib in [vcpu,tcpu]:
   t=time.time();out.append(lib.cpu(p,y));print(n,u,lib.__name__,time.time()-t)
  assert np.array_equal(*out)
