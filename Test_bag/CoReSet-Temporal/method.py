"""Attribute calibration using TRAIN-derived channel biases and local dynamics."""
import torch
import forward as fw
from torch.nn.functional import avg_pool1d
# Offsets suggested by TRAIN activation rate discrepancies, in AU order.
au_shift=[-.08,-.08,-.045,-.06,-.06,-.02,-.13,0,0,-.01,-.035,.04,.025,-.035,-.03]
# Mean TRAIN expression distributions of all references and nearest references.
population=[.287,.2496,.0947,.0956,.0067,.1598,.0357,.0708]
nearest=[.322,.370,.0344,.0814,.0023,.0572,.0202,.1124]
raw=[.1439,.2779,.1051,.1655,.0129,.1793,.0563,.0590]
# global mixing, gain, uniform threshold offset, channel bias scale, candidate contrast.
AU=[
 [.75,1.25,.025,0,1],[0,1,0,0,1],[.5,1.4,.025,0,1],[1,1,0,0,1],
 [.75,1.25,0,.5,1],[.75,1.25,0,1,1],[.75,1.5,0,1,1.1],[.75,1.5,0,1.5,1.15],
 [.5,1.5,0,1,1.15],[.5,1.25,0,.5,1.1],[.5,1.25,0,1,1.2],[.5,1,0,1,1.25],
 [.75,1.25,0,1,1.2],[1,1.25,0,1,1.1],[.5,1.5,0,1.5,1.3],[.75,1.5,0,1.5,1.3],
 [.5,1.25,0,2,1.4],[.75,1.5,0,2,1.4]]
# local candidate contrast, temporal gain, mean scale, valence/arousal offsets, high-pass gain.
VA=[
 [.4,.6,.8,0,0,0],[1,1,1,0,0,0],[.4,.6,.8,.04,-.025,0],[.4,.6,.8,.08,-.04,0],
 [.4,.6,.8,.06,-.06,0],[.3,.6,.7,.05,-.02,0],[.25,.6,.7,.08,0,0],[.2,.6,.7,.04,0,0],
 [.2,.5,.8,.08,-.025,0],[.3,.5,.6,.08,0,0],[.4,.5,.8,.08,0,0],[.4,.7,.8,.04,0,0],
 [.2,.6,.6,.08,0,.25],[.35,.55,.7,.065,-.015,.25],[.3,.5,.7,.06,-.02,.5],
 [.3,.5,.75,.04,-.02,.25],[.25,.4,.65,.06,0,.4],[.4,.6,.75,.08,-.04,.4]]
# global mixing, prior strength, prior, temperature exponent, candidate contrast.
EX=[
 [.25,0,0,1,1],[0,0,0,1,1],[.5,0,0,1,1],[1,0,0,1,1],
 [0,.25,1,1,1],[.25,.5,1,1,1],[.5,.5,1,1,1],[.75,.5,1,1,1],
 [.25,.75,1,1,1],[.5,.75,1,1.15,1],[.5,.5,1,1.25,1],[.5,.5,1,1.4,1],
 [.25,.75,1,1,1.25],[.5,.75,1,1.2,1.25],[.25,.5,0,1,1],[.5,.8,0,1,1],
 [.75,.5,0,1.25,1],[.25,1,1,1.25,1.25]]
grids=[AU,VA,EX]
def config(idx):return [g[int(i)] for g,i in zip(grids,idx)]
def contrast(x,c):return x if c==1 else x.mean(0,keepdim=True).lerp(x,c)
def adjust(out,params):
 local=out['local']
 short=local.shape[1]<=750
 if isinstance(params,dict):params=params['short' if short else 'long' if local.shape[1]>1500 else 'medium']
 if short and params==config([0,0,0]):return fw.paper_postprocess(local)
 a,v,e=params
 if short:
  a,v,e=[g[1] if s==g[0] else s for s,g in zip(params,grids)]
 def mix(sl,w):
  return local[...,sl] if short or not w else local[...,sl].lerp(out['global'][...,sl],w)
 w,g,b,t,c=a
 au=contrast(mix(slice(15),w),c)
 mean=au.mean(1,keepdim=True)
 au=(mean+g*(au-mean)-b+t*au.new_tensor(au_shift)).clamp(0,1)
 c,g,s,vb,ab,h=v
 va=contrast(local[...,15:17],c)
 mean=va.mean(1,keepdim=True)
 z=s*mean+g*(va-mean)+va.new_tensor([vb,ab])
 if h:
  slow=avg_pool1d(va.transpose(1,2),51,1,25,count_include_pad=False).transpose(1,2)
  z=z+h*(va-slow)
 w,r,which,p,c=e
 ex=contrast(mix(slice(17,25),w),c)
 if r or p!=1 or c!=1:
  base=ex.new_tensor(nearest if which else population)
  ex=(ex.clamp_min(0)*(base/ex.new_tensor(raw)).pow(r)).pow(p)
  ex=ex/ex.sum(-1,keepdim=True).clamp_min(1e-8)
 return fw.paper_postprocess(torch.cat([au,z.clamp(-1,1),ex],-1))
