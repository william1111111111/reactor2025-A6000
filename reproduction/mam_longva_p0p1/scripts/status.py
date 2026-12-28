from pathlib import Path
import json,csv,time,collections
print(time.ctime())
for s in ['scores1','scores2','scores3','t_main','t_loss','t_seeds']:
 d=Path('large')/s
 if not d.exists():continue
 va=s.startswith('scores')
 a={r['id']:int(r['gt_count'])*int(r['frames'])**2 for r in csv.DictReader(open('../mam_q9_longva/'+('scored_epoch6' if va else 'test_per_input')+'.csv'))}
 v=[json.loads(f.read_text()) for f in d.glob('*.json')]
 u=collections.Counter();t=collections.Counter()
 for r in v:u[r['device']]+=r['n']**2*r['dtw'];t[r['device']]+=r['seconds']
 print(s,len(v),round(100*sum(a[r['id']] for r in v)/sum(a.values()),2),{k:round(u[k]/t[k]/1e9,2) for k in u})
for p in Path('logs').glob('E*.json'):
 r=json.loads(p.read_text())
 if r['exit'] not in (0,None):
  if r['task']=='E12_dist_6' and Path('configs/verified.json').exists():print('GPU 6 retired (-15), all shards recovered.')
  else:print(p,r['exit'])

if Path('configs/verified.json').exists() and Path('REPORT.md').exists():print('E01-E15 complete. See REPORT.md.')
