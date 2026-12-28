from testcommon import *
from fast_frc import candidate_frc
from concurrent.futures import ThreadPoolExecutor
a=baseline()
def audit(i):
 k=src[i]['id'];y=getgt(i);assert torch.isfinite(y).all()
 err=abs(candidate_frc(y.numpy(),a[k].numpy()).sum()-float(ref[k]['baseline_FRC']))
 assert err<1e-6,(i,err)
 return dict(id=k,path=str(pool/f'{ix[k]}.pt'),k=len(y),frc_error=err)
with ThreadPoolExecutor(6) as tp:out=list(tp.map(audit,range(1250)))
assert sum(r['k'] for r in out)==97826
print(max(r['frc_error'] for r in out))
write(C/'test_gt.csv',out)
