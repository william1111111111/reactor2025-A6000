from base import *
src=ids('test')
basefile=P/'TEST1250_all_session/Mam-Reactor.pt'
ref={x['id']:x for x in rows(F/'test_per_input.csv')}
pool=P/'coreset_long/cache'
keys=(P/'REACT2025_OneDrive/test_inputs.txt').read_text().splitlines()
ix={k:i for i,k in enumerate(keys)}
assert len(ix)==len(src)==len(keys)==len(ref)==1250 and set(ix)==set(ref)=={x['id'] for x in src}
def getgt(i):
 x=src[i];k=x['id']
 g=load(pool/f'{ix[k]}.pt')
 assert g.shape==(int(ref[k]['gt_count']),int(x['frames']),25)
 return g
def baseline():
 a=load(basefile)
 return dict(zip(a['ids'],a['PRED']))
def getraw(i,s=1):
 a=load(B/f'test{s}/{i}.pt')
 assert a['id']==src[i]['id'] and a['s']==s and a['x'].shape==(10,int(src[i]['frames']),25)
 return a['x']
def locked(m):
 z=js(C/m/'selection.json');p=Path(z['path'])
 assert z['hash']==sha(p) and z['generator']==sha(ck(z['seed']))
 return str(p.with_suffix(''))
