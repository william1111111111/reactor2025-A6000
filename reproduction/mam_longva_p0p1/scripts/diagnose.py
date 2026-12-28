from testcommon import *
from framework.metrics.TLCCRobust import calculate_tlcc_robust
from concurrent.futures import ProcessPoolExecutor
from fast_frc import candidate_frc
base_predictions=baseline() if sys.argv[1]!='select' else None
def predictions(i):
 x=getraw(i)
 return base_predictions[src[i]['id']],adjust.apply(x,'linear'),adjust.apply(x,locked('Full'))
def select():
 pool=[x for x in src if int(x['frames'])>1500]
 chosen=[];seen=set()
 for q in [.25,.5,.75]:
  t=np.quantile([int(x['frames']) for x in pool],q)
  x=min([r for r in pool if r['session'] not in seen],key=lambda r:(abs(int(r['frames'])-t),r['id']))
  seen.add(x['session']);chosen.append(x|dict(percentile=q,target=t,query=1))
 save(C/'test_cases.json',chosen)
def plots():
 from matplotlib import pyplot as plt
 for j,x in enumerate(js(C/'test_cases.json')):
  i=next(i for i,r in enumerate(src) if r['id']==x['id'])
  base,lin,full=predictions(i);role,se,k=x['id'].split('/')
  y=np.load(D/'test/facial-attributes'/('listener' if role=='speaker' else 'speaker')/se/(k+'.npy')).reshape(-1,25);n=int(x['frames'])
  t=np.arange(n);raw=len(y)
  ys=np.stack([np.interp(t,np.linspace(0,n-1,raw),y[:,a]) for a in (15,16)],1)
  traces={'Paired GT':ys,'Baseline':base[1,:,15:17].numpy(),'Linear':lin[1,:,15:17].numpy(),'Full':full[1,:,15:17].numpy()}
  fig,axs=plt.subplots(2,1,figsize=(12,5.4),sharex=True,layout='constrained')
  table=dict(frame=t)
  for a,ax in enumerate(axs):
   for v in sorted(set(range(375,n-749,375))|set(range(750,n,750))|{n-750}):
    ax.axvline(v,color='#adb9c4',lw=.9 if v%750==0 else .55,ls='-' if v%750==0 else ':',zorder=0)
   for (label,ar),col,ls in zip(traces.items(),['#383e45','#338b79','#3276b4','#c04523'],['-','--',':','-']):
    ax.plot(t,ar[:,a],color=col,ls=ls,lw=1.25,label=label)
    table[label+('_V' if not a else '_A')]=ar[:,a]
   ax.set_ylabel(['Valence','Arousal'][a]);ax.set_xlim(0,n-1);ax.spines[['right','top']].set_visible(False)
  fig.suptitle(f"TEST   |   {x['id']}   |   q1",fontsize=13,fontweight='bold')
  axs[0].legend(ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.22))
  axs[1].set_xlabel(f"Source frame (0-based)    ·    Paired GT: {raw} to {n} frames, linear endpoint alignment    ·    Vertical lines: window starts and 750-frame boundaries")
  for ext in ['png','pdf']:
   p=O/f'figures/VA{j+1}.{ext}';f=tmp(p);fig.savefig(f,format=ext,dpi=200);f.replace(p)
  plt.close(fig);write(T/f'VA{j+1}.csv',[dict(zip(table,row)) for row in zip(*table.values())])
def anchor():
 out=[];details=[]
 for split in ['test']:
  past={r['id']:r for r in rows(F/'test_fast.csv')}
  for i,r in enumerate(src):
   n=int(r['frames']);k=r['id'];short=n<=750
   b,l,f=predictions(i)
   delta=torch.maximum(abs(f-l),abs(l-b)) if short else abs(l[:1]-f[:1])
   err=float(delta.max());ch=','.join(map(str,torch.where(delta.amax((0,1))>0)[0].tolist()))
   how='historical Baseline and TEST fusion replay' if short else 'TEST fusion replay'
   assert float(past[k]['anchor_max_diff'])==float(abs(l[0]-f[0]).max())
   details.append(dict(split=split,id=k,T=n,source=how,max_abs=err,channels=ch))
  for group,fun in [('T>750 q0',lambda n:n>750),('T<=750 q0-q9',lambda n:n<=750),('T=750 q0-q9',lambda n:n==750)]:
   d=[r for r in details if r['split']==split and fun(r['T'])]
   out.append(dict(split=split,seed=1,group=group,n=len(d),exact=np.mean([r['max_abs']==0 for r in d]) if d else 'NA',max_abs=max([r['max_abs'] for r in d],default='NA'),exceptions=' '.join(r['id'] for r in d if r['max_abs'])))
 x=torch.rand(10,750,25,generator=torch.Generator().manual_seed(1));x[...,:15].round_()
 assert torch.equal(x,adjust.apply(x,'linear')) and torch.equal(x,adjust.apply(x,'epoch6'))
 write(T/'anchor_detail.csv',details);write(T/'anchor_check.csv',out)
def work(i):
 path=B/f'diagnostics/{i}.json'
 if path.exists():return js(path)
 key=src[i]['id'];b,l,f=predictions(i);sp=np.load(D/'test/facial-attributes'/(key+'.npy')).reshape(-1,25).astype('f')
 sp[:,:15]=np.round(sp[:,:15])
 if i in (0,1,14,40,571,950):
  np.testing.assert_allclose(candidate_frc(getgt(i).numpy(),f.numpy()).sum(),float(ref[key]['longva_q9_FRC']),atol=1e-6)
 rec=[]
 for name,t in [('Baseline',b),('Full',f)]:
  a=t.numpy();assert np.array_equal(a[:,:,:15],a[:,:,:15].round())
  x=a[1:9,:,15:].astype(float);x-=x.mean(1,keepdims=True)
  en=np.einsum('qtd,qtd->qd',x,x);c=np.einsum('qtd,rtd->qrd',x,x)
  rem=np.maximum(0,en[:,None]-np.divide(c*c,en[None],out=np.zeros_like(c),where=en[None]>0))
  den=7*en.sum();num=rem[~np.eye(8,dtype=bool)].sum()
  sync=calculate_tlcc_robust(a,sp,seconds=2,fps=25,variance_epsilon=1e-12,min_overlap=3)
  lag=np.array(sync['selected_lags']);peak=np.array(sync['peak_correlations'])
  rec.append(dict(id=key,config=name,E=num/den if den else None,energy=den,sse=num,lag=lag.tolist(),peak=peak.tolist(),labels=a[1:9,:,17:].mean(1).argmax(1).tolist()))
 save(path,rec);return rec
def diag():
 with ProcessPoolExecutor(8) as ex:allr=list(ex.map(work,range(len(src))))
 tr=[];sync=[];detail=[]
 for j,m in enumerate(['Baseline','Full']):
  rr=[z[j] for z in allr];e=[z['E'] for z in rr if z['E']!=None]
  tr.append(dict(split='test',config=m,seed=1,n=len(rr),valid=len(e),E=np.mean(e),zero=len(rr)-len(e)))
  for r in rr:detail.append({k:r[k] for k in ('id','config','E','energy','sse')}|dict(split='test',seed=1))
  for group,sl in [('q0',slice(0,1)),('q1-q9',slice(1,10)),('all',slice(0,10))]:
   lag=np.abs([z['lag'][sl] for z in rr]);peak=np.array([z['peak'][sl] for z in rr])
   good=np.isfinite(peak)&np.isfinite(lag)
   sync.append(dict(split='test',config=m,seed=1,n=len(rr),group=group,valid_pairs=good.sum(),invalid_no_peak=(~good).sum(),lag=np.nanmean(np.nanmean(lag,1)),peak=np.nanmean(np.nanmean(peak,1))))
 write(T/'trajectory_input.csv',detail);write(T/'trajectory.csv',tr)
 for r in sync:
  prefix='baseline' if r['config']=='Baseline' else 'longva_q9'
  r['FRSyn_q0']=np.mean([float(a[prefix+'_FRSyn']) for a in ref.values()])
 write(T/'synchrony.csv',sync)
if __name__=='__main__':dict(select=select,anchor=anchor,plots=plots,diag=diag)[sys.argv[1]]()
