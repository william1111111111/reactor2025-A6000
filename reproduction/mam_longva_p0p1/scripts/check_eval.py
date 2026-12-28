from base import *
import vcpu,cpu
rng=np.random.default_rng(45)
for packed in (0,1):
 x=rng.normal(size=(10,124,25)).astype('f');y=rng.normal(size=(11,124,25)).astype('f')
 if packed:
  for a in (x,y):a[:,:,:15]=a[:,:,:15]>0
 ref=cpu.cpu(x,y)
 if sys.argv[1]!='cpu':
  import vgpu
  z=vgpu.frd(x[:7],y)
 else:z=vcpu.cpu(x[:7],y)
 print(packed,abs(z-ref[:7]).max());np.testing.assert_allclose(z,ref[:7],atol=1e-10,rtol=1e-12)
