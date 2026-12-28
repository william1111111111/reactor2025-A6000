from history import *
plan=js(O/'plan.json')
h=list(data('test'))
def get(m):return js(C/m/'selection.json')
def val(m):
 z=get(m);p=Path(z['path']);s=z['seed']
 assert sha(p)==z['hash'] and sha(ck(s))==z['generator']
 vv=[]
 for x in z['validation']:
  if x['config']=='linear':continue
  e=x['epoch'] if 'epoch' in x else int(x['config'][5:])
  gap=max(0,1.05-x['FRC'])/1.05+max(0,abs(x['FRDiv']-.15)-.005)/.15
  vv.append(dict(split='val',seed=s,config=m,n=1142,epoch=e,selected=z['mode']==f'epoch{e}',violation=gap,origin=z.get('origin','new'))|{k:x[k] for k in metrics[:-1]})
 assert len(vv)==3 and min(vv,key=lambda x:(x['violation'],x['FRD'],-x['FRC'],x['epoch']))['selected']
 return vv
def main():
 r=rows(T/'length_bins.csv')
 if any(a['split']=='val' for a in r):
  write(T/'val_length_bins.csv',[a for a in r if a['split']=='val'])
  write(T/'length_bins.csv',[a for a in r if a['split']=='test'])
 text(T/'missing.csv','split,config,id,reason\n')
 for split in ('test','val'):
  q=rows(T/(('val_' if split=='val' else '')+'length_bins.csv'))
  write(T/(split+'_main.csv'),[dict(split=split,seed=1,n=a['n'],config=a['config'],origin='historical')|{k:a[k] for k in metrics} for a in q if a['bin']=='All' and a['comparator']!='Linear'])
def read(stage):
 d=B/f't_{stage}';assert (d/'complete').exists()
 z=[js(d/f'{i}.json') for i in range(1250)]
 assert len(list(d.glob('*.json')))==1250 and sum(t['k'] for t in z)==97826 and all(a['id']==b['id'] and a['n']==int(b['frames']) and a['k']==b['k'] for a,b in zip(z,h))
 return z
def queries():
 a=read('main');qrows=[];cr=[];allq=[];sup={};support=[]
 diag=[js(B/f'diagnostics/{i}.json') for i in range(len(a))]
 for z in a:
  role,sess,_=z['id'].split('/')
  if (role,sess) not in sup:
   other='speaker' if role=='listener' else 'listener'
   files=list((D/'test/facial-attributes'/other/sess).glob('*.npy'))
   assert len(files)==z['k']
   labs=[np.load(p).reshape(-1,25)[:,17:25].mean(0).argmax() for p in files]
   sup[role,sess]=np.bincount(labs,minlength=8)>0
  support.append(sup[role,sess])
 for j,m in enumerate(['Baseline','Full']):
  items=[r[m] for r in a];c=np.array([r['ccc'] for r in items]);d=np.array([r['minFRD'] for r in items])
  labels=np.array([r[j]['labels'] for r in diag]);assert labels.shape==(1250,8)
  assert all(r[j]['id']==k['id'] and r[j]['config']==m for r,k in zip(diag,a))
  for key,v in [('FRC',c),('FRD',d)]:
   np.testing.assert_allclose(v.sum(1),[x[m][key] for x in h],atol=1e-5,rtol=0)
  tag=dict(split='test',seed=1,config=m,n=len(a))
  for q in range(10):
   exp=0<q<9
   qrows.append(tag|dict(q=q,kind='explicit' if exp else ('mixture' if q else 'anchor'),CCC=c[:,q].mean(),FRD=d[:,q].mean(),below_anchor=(c[:,q]<c[:,0]).mean(),support=np.mean(np.array(support)[:,q-1]) if exp else 'NA',realized=np.mean(labels[:,q-1]==q-1) if exp else 'NA'))
  for i,t in enumerate(items):
   assert len(t['gt_min'])==a[i]['k'] and abs(np.mean(t['gt_min'])-t['cover'])<1e-10
   for q in range(10):allq.append(dict(split='test',seed=1,config=m,id=a[i]['id'],q=q,CCC=c[i,q],FRD=d[i,q],lag=diag[i][j]['lag'][q],peak=diag[i][j]['peak'][q]))
  win=d[:,9]<d[:,1:9].min(1)
  cr.append(tag|{k:np.mean([x[k] for x in items]) for k in ['FRDiv','cover','distinct','hung']}|dict(mix_FRD_win=int(win.sum()),mix_both=int((win&(c[:,9]>c[:,1:9].max(1))).sum())))
 for name,z in [('queries',qrows),('coverage',cr),('query_input',allq)]:write(T/(name+'.csv'),z)
def selection():
 for name,ls in [('ablation',['E06','E03','E04','E05','Full']),('seed',['Full','E09','E10'])]:
  vv=sum([val(m) for m in ls],[])
  write(T/f'val_{name}_epochs.csv',vv);write(T/f'val_{name}_selected.csv',[r for r in vv if r['selected']])
def score(which):
 configs=['E06','E03','E04','E05','Full'] if which=='loss' else ['Baseline','Full','Baseline2','Full2','Baseline3','Full3']
 z=read(which);tab=[];details=[]
 for m in configs:
  old=m in ['Baseline','Full','E06']
  s=int(m[-1]) if which=='seeds' and not old else 1
  model=('Full' if 'Full' in m else 'Baseline') if which=='seeds' else m
  key=m if s==1 else {2:'E09',3:'E10'}[s]
  e='NA' if model=='Baseline' else int(get(key)['mode'][5:])
  r=[x['Diverse' if m=='E06' else m] for x in (h if old else z)]
  tag=dict(split='test',seed=s,config=model,epoch=e,origin='historical' if old else 'new')
  vals=np.array([[v[k] for k in metrics] for v in r])
  assert np.isfinite(vals).all() and vals.shape==(1250,5)
  for a,b in zip(h,r):
   details.append(tag|dict(id=a['id'],T=a['frames'],refs=a['k'])|{k:b[k] for k in metrics})
   if int(a['frames'])<=750 and s==1:np.testing.assert_allclose([b[k] for k in metrics],[a['Baseline'][k] for k in metrics],rtol=0,atol=1e-5)
  tab.append(tag|dict(n=len(r))|dict(zip(metrics,vals.mean(0))))
 if which=='seeds':
  for s in (1,2,3):
   u,v=[r for r in tab if r['seed']==s];tab.append(v|dict(config='Full-Baseline')|{k:v[k]-u[k] for k in metrics})
  for m in ('Baseline','Full','Full-Baseline'):
   vs=[x for x in tab if x['config']==m]
   for k,fun in [('mean',np.mean),('sd',lambda x:np.std(x,ddof=1))]:
    tab.append(dict(split='test',seed=k,config=m,epoch='NA',origin='aggregate',n=1250)|{j:fun([x[j] for x in vs]) for j in metrics})
  write(T/'seeds.csv',tab)
 else:write(T/'test_ablation.csv',tab)
 write(T/f'test_{which}_input.csv',details)
if __name__=='__main__':
 for task in sys.argv[1:]:
  if task in ('loss','seeds'):score(task)
  else:dict(main=main,queries=queries,selection=selection)[task]()
