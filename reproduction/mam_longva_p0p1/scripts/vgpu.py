import torch,ctypes as ct,numpy as np
from pathlib import Path
fn=ct.CDLL(str(Path(__file__).parent/'variable.so')).run
fn.restype=None
fn.argtypes=[ct.c_void_p]*2+[ct.c_int]*3+[ct.c_void_p]*3+[ct.c_int]*2
def frd(p,t):
    assert 0<p.shape[0]<=100 and p.shape[2]==t.shape[2]==25 and np.isfinite(p).all() and np.isfinite(t).all()
    n,m,r=len(p[0]),len(t[0]),len(t)
    arrays=[np.ascontiguousarray(x.transpose(0,2,1),dtype=np.float32) for x in (p,t)]
    packed=all(np.all((z[:,:15]==0)|(z[:,:15]==1)) for z in arrays)
    if packed:
        for z in arrays:
            z[:,0].view(np.uint32)[:]=np.sum(z[:,:15].astype(np.uint32)*(1<<np.arange(15,dtype=np.uint32))[None,:,None],axis=1)
    a,b=[torch.from_numpy(z).cuda() for z in arrays]
    edge=torch.empty(3,len(p),r,3,m+1,dtype=torch.double,device='cuda')
    res=torch.empty(len(p),r,3,dtype=torch.double,device='cuda')
    fn(a.data_ptr(),b.data_ptr(),n,m,r,edge.data_ptr(),res.data_ptr(),torch.cuda.current_stream().cuda_stream,int(packed),len(p))
    y=res.cpu().numpy()
    assert np.isfinite(y).all()
    return y[:,:,0]/15+y[:,:,1]+y[:,:,2]/8
