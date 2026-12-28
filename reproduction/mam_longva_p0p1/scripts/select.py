from base import *
plan=js(O/'plan.json');keys=['FRC','FRD','FRDiv','FRVar']
def choose(s):
 new={1:['E03','E04','E05'],2:['E09'],3:['E10']}[s]
 src=ids('val')
 z=[js(B/f'scores{s}/{i}.json') for i in range(len(src))]
 assert len(z)==1142 and sum(r['k'] for r in z)==81770 and all(r['id']==t['id'] and r['seed']==s for t,r in zip(src,z))
 for m in new:
  out=C/m;out.mkdir(exist_ok=True)
  vals=[]
  for e in plan['epochs']:
   rr=[r['metrics'][f'{m}_{e}'] for r in z]
   stats={k:float(np.mean([r[k] for r in rr])) for k in keys}
   assert np.isfinite(list(stats.values())).all()
   save(out/f'val{e}.json',dict(summary=dict(inputs=len(z),input_reference_pairs=sum(r['k'] for r in z),**stats)))
   vals.append(dict(split='val',config=m,seed=s,n=len(z),epoch=e,**stats))
  p=Path(subprocess.check_output([sys.executable,str(L/'select_epoch.py'),'--run',str(out)],text=True).strip())
  path=B/m/p.name
  a=load(path);assert a.shape==(6,) and torch.isfinite(a).all()
  item=dict(seed=s,config=m,mode=p.stem,generator=sha(ck(s)),hash=sha(path),path=str(path),validation=vals,rule=plan['rule'],feasible=[v['epoch'] for v in vals if v['FRC']>=1.05 and .145<=v['FRDiv']<=.155])
  if (out/'selection.json').exists():assert js(out/'selection.json')==item
  else:save(out/'selection.json',item)
  print(m,item['mode'],stats)
if __name__=='__main__':
 for s in map(int,sys.argv[1:]):choose(s)
