from base import *
metrics=['FRC','FRD','FRDiv','FRVar','FRSyn']
def keyed(rs,n):
 a={r['id']:r for r in rs};assert len(a)==len(rs)==n;return a
def data(split):
 src=ids(split);n=len(src)
 if split=='test':
  a=keyed(rows(F/'test_per_input.csv'),n)
  for x in src:
   z=a[x['id']];assert z['frames']==x['frames']
   yield x|dict(k=int(z['gt_count']))|{m:{k:float(z[t+'_'+k]) for k in metrics} for m,t in zip(('Baseline','Linear','Full','Diverse'),('baseline','linear','longva_q9','diverse_q9'))}
 else:
  l,f,v=[keyed(rows(p),n) for p in (P/'mam_recover/scored_linear.csv',F/'scored_epoch6.csv',V/'scored_epoch6.csv')]
  b={z['clip_id']:z for z in (hist(i) for i in range(n))};assert len(b)==n
  for x in src:
   i=x['id'];z=b[i];assert all(r[i]['frames']==x['frames'] and int(r[i]['gt_count'])==z['gt_count'] for r in (l,f,v))
   yield x|dict(k=z['gt_count'],Baseline={k:z[{'FRD':'exact_FRD','FRSyn':'official'}.get(k,k)] for k in metrics})|{m:{k:float(r[i][k]) for k in metrics[:-1]} for m,r in [('Linear',l),('Full',f),('Diverse',v)]}
if __name__=='__main__':
 bins=[];boots=[];checks=[]
 for split,n,pairs in [('val',1142,81770),('test',1250,97826)]:
  a=list(data(split));assert len(a)==n and sum(x['k'] for x in a)==pairs
  for name,vs in [('All',a),('T<=750',[x for x in a if int(x['frames'])<=750]),('751-1500',[x for x in a if 750<int(x['frames'])<=1500]),('T>1500',[x for x in a if int(x['frames'])>1500])]:
   for m,c in [('Baseline',None),('Linear','Baseline'),('Full','Baseline'),('Full','Linear'),('Diverse',None)]:
    if name!='All' and m=='Diverse':continue
    d=dict(split=split,seed=1,bin=name,n=len(vs),sessions=len(set(x['session'] for x in vs)),config=m,comparator=c or 'NA')
    for k in metrics:
     if vs and k in vs[0][m]:d[k]=np.mean([z[m][k] for z in vs])
    if c and vs:
     delta=np.mean([z[m]['FRD']-z[c]['FRD'] for z in vs]);den=np.mean([z[c]['FRD'] for z in vs]);d.update(delta=delta,reduction_pct=-100*delta/den if den else 'NA')
    bins.append(d)
  for r in [b for b in bins if b['split']==split and b['bin']=='All' and b['config']!='Diverse']:
   sub=[b for b in bins if b['split']==split and b['bin']!='All' and b['config']==r['config'] and b['comparator']==r['comparator']]
   assert sum(b['n'] for b in sub)==n
   for k in metrics:
    if k in r:assert abs(sum(b['n']*b[k] for b in sub if b['n'])/n-r[k])<1e-9
  if split=='test':
   g=np.array([x['session'] for x in a]);h=np.stack([g==j for j in sorted(set(g))]).astype(float);k=len(h)
   ix=np.random.default_rng(2026).integers(k,size=(10000,k))
   for m in ['Baseline','Linear','Diverse']:
    d=np.array([z['Full']['FRD']-z[m]['FRD'] for z in a]);dist=(h@d)[ix].sum(1)/h.sum(1)[ix].sum(1)
    lo,hi=np.percentile(dist,[2.5,97.5]);boots.append(dict(split=split,seed=1,n=n,sessions=k,config='Full-'+m,delta=d.mean(),low=lo,high=hi,rng=2026,draws=10000,method='paired session, input weighted'))
 write(T/'length_bins.csv',bins);write(T/'bootstrap.csv',boots);write(T/'missing.csv',[])
