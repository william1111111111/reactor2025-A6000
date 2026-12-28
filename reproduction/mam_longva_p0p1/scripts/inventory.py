from base import *
import difflib
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
rev='c640d9f330ad45ee31093c90ec944782d5a3f66b'
audit=[]
for line in (C/'tree').read_text().splitlines():
 _,_,h,p=line.split()
 f=(R/p);z=f.read_bytes()
 actual=hashlib.sha1(b'blob '+str(len(z)).encode()+b'\0'+z).hexdigest()
 audit.append(dict(file=p,expected=h,actual=actual,match=h==actual))
write(O/'diffs/reference.csv',audit)
assert all(a['match'] for a in audit)
meta=dict(ref=rev,weights={},inputs={},protocol='750/375 last triangle .95/.95 1.8/.4/1.6; all opposite role full length',started=time.time())
assets=[]
for s in (1,2,3):
 d=folder(s);c=next((d/'va3').glob('*.pth'));assert sha(c)==js(d/'va3/verified.json')['weight']
 v=js(d/'all_session/summary.json');assert v['n']==1142
 a=torch.load(c,map_location='cpu',weights_only=False)
 if s==1:
  assert all(torch.equal(t,a['state_dict'][k]) for k,t in fw.load_model('cpu').state_dict().items())
 meta['weights'][s]=sha(ck(s))
 assets.append(dict(task='E01',split='val',seed=s,config='Baseline',asset=str(d/'all_session'),generator=str(ck(s)),hash=sha(ck(s)),n=v['n'],FRC=v['FRC'],FRD=v['exact_FRD'],decision='reused',evidence=str(d/'va3/verified.json'),warmstart=js(d/'va3/config.json').get('warmstart_emotion_checkpoint')))
for sp,n in [('train',3320),('val',1142),('test',1250)]:
 pp=fw.sources(D/sp);assert len(pp)==n
 a=[dict(id=p.with_suffix('').as_posix(),frames=int(np.load(D/sp/'facial-attributes'/p,mmap_mode='r').size//25),session=p.parts[1]) for p in pp]
 write(C/(sp+'.csv'),a);meta['inputs'][sp]=sha(C/(sp+'.csv'))
 if sp=='train':continue
 if sp=='val':
  assert {x['id'] for x in a}=={r['id'] for r in rows(F/'scored_epoch6.csv')}
 else:
  q=load(P/'TEST1250_all_session/Mam-Reactor.pt');m={r['id']:r['frames'] for r in a}
  assert len(q['ids'])==len(q['PRED'])==1250 and set(q['ids'])==set(m)
  assert all(t.shape==(10,m[k],25) and torch.isfinite(t).all() for k,t in zip(q['ids'],q['PRED']))
for name in ['train.py','choose.py','features.py','adjust.py','infer.py']:
 text(O/'diffs'/(name+'.diff'),''.join(difflib.unified_diff((V/name).read_text().splitlines(True),(F/name).read_text().splitlines(True))))
assert (V/'train_ids.csv').read_bytes()==(F/'train_ids.csv').read_bytes()
for d in [V,F]:
 for e in (2,4,6):
  assert len(rows(d/f'scored_epoch{e}.csv'))==1142
  assets.append(dict(task='E06' if d==V else 'Full',split='val',seed=1,config=f'{d.name}/epoch{e}',asset=str(d/f'scored_epoch{e}.csv'),n=1142,calibration=str(d/f'epoch{e}.pt'),calhash=sha(d/f'epoch{e}.pt'),decision='reused'))
for k,path,n in [('Linear',P/'mam_recover/scored_linear.csv',1142),('All',F/'test_per_input.csv',1250),('anchor',F/'test_fast.csv',1250),('Baseline',P/'TEST1250_all_session/Mam-Reactor.pt',1250),('GT',A,1142),('web_old',P/'web_only_20261219/results/mars_primary.json',1142)]:
 assets.append(dict(task='E01',seed=1,config=k,split='val' if n==1142 else 'test',asset=str(path),n=n,decision='excluded: FRC 1.0885' if k=='web_old' else 'reused'))
for x in assets:
 x.update(version=rev,input_digest=meta['inputs'][x['split']],protocol=meta['protocol'],generator=str(ck(x['seed'])),hash=meta['weights'][x['seed']])
write(O/'inventory.csv',assets);save(C/'manifest.json',meta)
print('inventory OK')
