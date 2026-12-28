from collect import *
import datetime
def test():
 main()
 selection()
 queries()
 score('loss');score('seeds')
 for s in (1,2,3):
  z=js(C/['Full','E09','E10'][s-1]/'selection.json')
  assert z['generator']==sha(ck(s))
  if s>1:
   g=js(B/f'test{s}/complete.json')
   assert (g['gen'],g['cal'],g['ids'])==(sha(ck(s)),z['hash'],sha(C/'test.csv'))
   assert (C/['E09','E10'][s-2]/'selection.json').stat().st_mtime<=(B/f'test{s}/meta.json').stat().st_mtime
 for m in ('E03','E04','E05'):
  assert (C/m/'selection.json').stat().st_mtime<=min(p.stat().st_mtime for p in (B/'t_loss').glob('*.json'))
 bins=rows(T/'length_bins.csv')
 for a in bins:
  if a['bin']!='All' or a['config']=='Diverse':continue
  z=[r for r in bins if r['bin']!='All' and all(r[k]==a[k] for k in ['config','comparator'])]
  assert sum(int(r['n']) for r in z)==1250
  for k in metrics:assert abs(sum(float(r[k])*int(r['n']) for r in z)/1250-float(a[k]))<1e-9
 t={r['config']:r for r in rows(T/'test_main.csv')}
 for r in rows(T/'bootstrap.csv'):assert abs(float(r['delta'])-float(t['Full']['FRD'])+float(t[r['config'][5:]]['FRD']))<1e-9
 for z in rows(T/'anchor_check.csv'):assert float(z['max_abs'])==0 and float(z['exact'])==1
 assert len(rows(T/'anchor_detail.csv'))==1250 and len(rows(T/'trajectory_input.csv'))==2500
 for i,x in enumerate(js(C/'test_cases.json'),1):assert len(rows(T/f'VA{i}.csv'))==int(x['frames']) and x['query']==1
 out=[]
 for group in ['scores1','scores2','scores3','t_main','t_loss','t_seeds']:
  val=group.startswith('scores')
  src=ids('val' if val else 'test')
  d=B/group
  a=[js(d/f'{i}.json') for i in range(len(src))]
  assert all(v['id']==w['id'] and int(w['frames'])==v['n'] for v,w in zip(a,src))
  assert sum(v['k'] for v in a)==(81770 if val else 97826)
  if val:
   assert all(v['seed']==int(group[-1]) for v in a)
   for v in a:assert v['dtw']==(0 if v['n']<=750 else (1+9*len(v['metrics']))*v['k'])
  extra=[v for v in a if 'Full' in v.get('metrics',{}) and v['n']>750]
  t1=max(p.stat().st_mtime for p in d.glob('*.json'))
  t0=min((d/f'{i}.json').stat().st_mtime-v['seconds'] for i,v in enumerate(a))
  out.append(dict(stage=group,split='val' if val else 'test',n=len(a),dtw=sum(v['dtw'] for v in a),extra_Full=len(extra),extra_pairs=9*sum(v['k'] for v in extra),workers=' '.join(sorted(set(v['device'] for v in a))),worker_seconds=sum(v['seconds'] for v in a),elapsed_seconds=t1-t0))
 write(T/'accounting.csv',out)
 a=read('main')
 errors={m:{k:max(abs(r[m][k]-b[m][k]) for r,b in zip(a,h)) for k in metrics} for m in ('Baseline','Full')}
 assert max(v for e in errors.values() for v in e.values())<1e-5
 assert len(set(js(C/m/'selection.json')['hash'] for m in plan['seeds']))==7
 assert len(rows(T/'query_input.csv'))==25000
 for s in ['val','test','train']:assert sha(C/f'{s}.csv')==plan['id_hash'][s]
 assert all(r['match']=='True' for r in rows(O/'diffs/reference.csv'))
 assert len(rows(O/'diffs/official.csv'))==7 and len(rows(O/'diffs/official_check.csv'))==3
 save(C/'verified.json',dict(complete=True,dtw_pairs=sum(r['dtw'] for r in out),max_per_input_error=errors,bins=True,locks=True,inputs=True,anchors=True))
if __name__=='__main__':test()
