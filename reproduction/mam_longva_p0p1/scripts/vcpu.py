import ctypes as c, numpy as np,time,os
from pathlib import Path
fn=c.CDLL(str(Path(__file__).with_name('variablecpu.so'))).cpu
fn.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_int,c.c_void_p,c.c_int,c.c_int,c.c_int];fn.restype=None
def cpu(p,y):
 p,y=[np.ascontiguousarray(z,dtype='float32') for z in (p,y)]
 assert p.shape==(len(p),y.shape[1],25) and y.shape[-1]==25
 packed=all(((z[:,:,:15]==0)|(z[:,:,:15]==1)).all() for z in (p,y))
 r=np.empty((3,len(p),len(y)),dtype='float64')
 fn(p.ctypes.data,y.ctypes.data,p.shape[1],len(y),r.ctypes.data,int(packed),int(os.getenv('NT',40)),len(p))
 return r[0]/8+r[1]+r[2]/15
