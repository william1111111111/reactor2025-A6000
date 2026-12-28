from testcommon import *
from framework.metrics.FRD import _func as frd
from framework.metrics.FRC import _func as frc
from framework.metrics.TLCC import _func as lag
from fast_frc import candidate_frc
from tcpu import cpu
from tslearn.metrics import dtw
audit=[]
for i in [0,1,14]:
 p=adjust.apply(getraw(i),locked('Full'))[:3,:129].contiguous()
 y=getgt(i)[:4,:129].contiguous()
 with np.errstate(all='ignore'):
  a=float(frd(y,p));b=float(frc(y,p))
 v=cpu(p.numpy(),y.numpy()).min(1).sum()
 w=candidate_frc(y.numpy(),p.numpy()).sum()
 audit.append(dict(i=i,official_FRD=a,optimized_FRD=v,official_FRC=b,optimized_FRC=w))
 print(a,v,b,w)
 np.testing.assert_allclose([a,b],[v,w],atol=1e-6,rtol=1e-6)
write(O/'diffs/official_check.csv',audit)
