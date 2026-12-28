from base import *
# Retire only cache shards created in this isolated run after downstream integrity checks.
import shutil
for stage in sys.argv[1:]:
 assert stage in ('train','val','test')
 for s in (1,2,3):
  d=B/f'{stage}{s}'
  assert d.resolve()==d and d.is_dir()
  dest=C/f'retired_{stage}{s}.json'
  if dest.exists():continue
  exp=[m for m in ('E03','E04','E05','E09','E10') if js(O/'plan.json')['seeds'][m]==s]
  if stage=='train':
   assert (C/'permutations.json').exists()
   for m in exp:
    assert js(O/f'logs/{m}_fit.json')['exit']==0
    st=torch.load(B/m/'resume.pt',map_location='cpu',weights_only=False)
    assert st['e']==6 and st['tag']==js(d/'complete.json') and torch.equal(st['p'],load(B/m/'epoch6.pt'))
    assert all(load(B/m/f'epoch{e}.pt').numel()==6 for e in (2,4,6))
  elif stage=='val':
   assert len(list((B/f'scores{s}').glob('*.json')))==1142
   assert all(js(C/m/'selection.json')['generator']==sha(ck(s)) for m in exp)
  else:assert js(C/'verified.json')['complete']
  n={'train':2750,'val':1142,'test':1250}[stage]
  audit=C/f'shards_{stage}{s}.csv'
  if not audit.exists():
   parts=sorted(d.glob('*.pt'));assert len(parts)==n
   assert all(p.stem.isdigit() and not p.is_symlink() and p.stat().st_size>0 and p.stat().st_mtime>=js(C/'manifest.json')['started'] for p in parts)
   write(audit,[dict(index=p.stem,size=p.stat().st_size) for p in parts])
  z=rows(audit);assert len(z)==n and len({r['index'] for r in z})==n
  if stage=='test':
   assert all((d/(r['index']+'.pt')).stat().st_size==int(r['size']) for r in z)
   save(C/f'predictions{s}.json',dict(path=str(d),items=n,bytes=sum(int(r['size']) for r in z),seed=s,layout='raw Linear' if s==1 else 'Baseline and Full',ids=sha(C/'test.csv')))
   save(dest,dict(stage=stage,s=s,items=0,bytes=0,retained=n,reason='Keep final TEST evidence on server'))
   continue
  for row in z:
   assert row['index'].isdigit()
   p=d/(row['index']+'.pt')
   if p.exists():
    assert p.stat().st_size==int(row['size']) and p.resolve()==p
    p.unlink()
  tag=dict(stage=stage,s=s,items=n,bytes=sum(int(r['size']) for r in z),retired=time.time(),path=str(d))
  save(dest,tag);print(tag)
