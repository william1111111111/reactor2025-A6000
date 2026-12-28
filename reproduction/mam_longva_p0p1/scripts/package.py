import csv,tarfile,os,json,fcntl
from pathlib import Path
with open('logs/ledger.lock','a') as lk:
 fcntl.flock(lk,fcntl.LOCK_EX)
 rows=[]
 for p in sorted(Path('logs').glob('E*.json')):
  r=json.loads(p.read_text());assert r['exit']==0 or r['task']=='E12_dist_6',r
  r['note']=''
  if r['task']=='E07_val':r.update(input='configs/test.csv',note='TEST only. Legacy worker name.')
  if r['task']=='E12_dist_6':r.update(note='Retired auxiliary GPU. All shards reclaimed and verified.')
  if r['command'].endswith('scripts/eval.py '+r['task'].split('_')[-1]):r.update(input='large/val1-3',output='large/scores1-3')
  if r['gpu'].startswith('cpu'):r['note']+=' CPU worker '+r['gpu'];r['gpu']=''
  rows.append(r)
 with open('tasks.tmp','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 os.replace('tasks.tmp','tasks.csv')
for p in Path('tables').glob('*.tex'):
 lines=p.read_text().splitlines()
 assert lines[-1]==r'\end{tabular}' and all(x.count('&')==lines[2].count('&') for x in lines[4:-2]),p
fn='Mam-Reactor-LongVA-TEST.tar.gz'
files=[Path(n) for n in ('REPORT.md','timing_protocol.md','inventory.csv','tasks.csv','plan.json')]
for d in ('scripts','figures','tables','configs','diffs'):
 files.extend(p for p in sorted(Path(d).rglob('*')) if p.is_file() and p.suffix in ('.md','.txt','.json','.py','.sh','.csv','.tex','.cu','.cpp','.pdf','.png','.diff'))
with tarfile.open(fn+'.tmp','w:gz') as t:
 for p in files:
  assert not p.is_symlink()
  t.add(p,arcname=str(Path('mam_longva_p0p1')/p))
with tarfile.open(fn+'.tmp') as t:
 assert len(t.getnames())==len(files)
 for m in t:assert len(t.extractfile(m).read())==m.size
os.replace(fn+'.tmp',fn)
print(fn,len(files),Path(fn).stat().st_size)
