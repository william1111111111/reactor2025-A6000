import trajectory
from base import *
head=adjust.head
params={'E03':(.3,0,2),'E04':(0,.5,2),'E05':(.3,.5,1),'E06':(0,0,1),'E09':(.3,.5,2),'E10':(.3,.5,2)}
def extra(pred,y,lengths,cfg):
 a,b,w=params[cfg]
 if not (a or b):return pred.new_zeros(())
 weight=torch.where(lengths>1500,float(w),1.)
 cost=0
 if a:cost=a*(trajectory.PairedFRD.apply(pred,y).mean(1)/pred.size(-2)**.5)
 if b:
  err=(pred[...,15:17]-y[...,15:17]).unflatten(-2,(32,pred.size(-2)//32))
  cost=cost+b*err.mean(-2).square().mean((1,2,3))
 return (weight*cost).mean()
def checks():
 torch.manual_seed(1)
 z=torch.rand(2,9,64,25,requires_grad=True);y=torch.rand(2,1,64,25);n=torch.tensor([1150,2200])
 a=trajectory.trajectory_loss(z,y,n);b=extra(z,y,n,'E09')
 assert torch.equal(a,b) and torch.equal(torch.autograd.grad(a,z)[0],torch.autograd.grad(b,z)[0])
 torch.testing.assert_close(extra(z,y,n,'E03')+extra(z,y,n,'E04'),b)
 torch.testing.assert_close(extra(z,y,n,'E05'),trajectory.trajectory_loss(z,y,n*0))
 old=trajectory.PairedFRD.apply
 trajectory.PairedFRD.apply=lambda *_:1/0
 assert extra(z,y,n,'E04')>0 and extra(z,y,n,'E06')==0
 trajectory.PairedFRD.apply=old
 save(C/'loss.json',dict(options=params,default_gradient_and_value_exact=True,skip_DTW_verified=True))
if sys.argv[1]=='check':checks();quit()
cfg=sys.argv[1];s={'E09':2,'E10':3}.get(cfg,1);d=B/f'train{s}';dst=B/cfg
dst.mkdir(exist_ok=True);tag=js(d/'complete.json');assert tag['generator']==sha(ck(s)) and tag['n']==2750
start=time.time();torch.manual_seed(1);torch.cuda.reset_peak_memory_stats()
p=torch.nn.Parameter(torch.zeros(6,device='cuda'))
opt=torch.optim.Adam([p],lr=.003)
src=(L/'train.py').read_text()
exec(src[src.index('def loss('):src.index('data = []')].replace('trajectory_loss(pred, y, lengths)','extra(pred,y,lengths,cfg)'))
data=[];lengths=[]
for i,key,n in csv.reader((F/'train_ids.csv').open()):
 a=load(d/(i+'.pt'));x,y=a['x'],a['y']
 assert (a['id']+'.npy',a['n'],a['s'])==(key,int(n),s) and x.shape==(9,512,25) and y.shape==(1,512,25) and torch.isfinite(x).all() and torch.isfinite(y).all()
 data.append((x,y));lengths.append(int(n))
X,Y=(torch.stack(t).cuda() for t in zip(*data));lengths=torch.tensor(lengths,device='cuda')
state=dst/'resume.pt';e0=0;spent=0
if state.exists():
 st=torch.load(state,map_location='cpu',weights_only=False);assert st['tag']==tag
 p.data.copy_(st['p']);opt.load_state_dict(st['opt']);torch.set_rng_state(st['rng']);e0=st['e'];spent=st['seconds']
for e in range(e0+1,7):
 vals=[];perm=torch.randperm(len(data))
 for j in perm.split(16):
  opt.zero_grad();v=loss(X[j],Y[j],lengths[j]);v.backward();opt.step();vals.append(v.detach())
 assert torch.isfinite(p).all()
 print(e,hashlib.sha256(perm.numpy().tobytes()).hexdigest(),torch.stack(vals).mean().item(),p.tolist())
 if e%2==0:dump(dst/f'epoch{e}.pt',p.detach().cpu())
 dump(state,dict(opt=opt.state_dict(),p=p.detach().cpu(),rng=torch.get_rng_state(),tag=tag,e=e,seconds=spent+time.time()-start))
save(dst/'done.json',dict(seed=s,config=cfg,seconds=spent+time.time()-start,allocated=torch.cuda.max_memory_allocated()/2**30,reserved=torch.cuda.max_memory_reserved()/2**30))
