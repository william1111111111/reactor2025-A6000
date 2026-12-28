from base import *
spec=dict(version='TEST',epochs=[2,4,6],train_rng=1,options=js(C/'loss.json')['options']|{'Full':[.3,.5,2]},seeds=dict(E03=1,E04=1,E05=1,E06=1,Full=1,E09=2,E10=3),rule='original select_epoch.py: minimize (relative FRC and FRDiv violation, FRD, -FRC, epoch)',calibration='six scalars; same loss preserve, keep, MSE, CCC',history=['Full','E06','Linear','Baseline'],id_hash=js(C/'manifest.json')['inputs'],cases='TEST T>1500 nearest q25,q50,q75 different sessions by ID; q1 fixed',metrics='Full length, same-session opposite role, independent max CCC and min FRD per query; sum ten then mean inputs')
if (O/'plan.json').exists():assert js(O/'plan.json')==spec
else:save(O/'plan.json',spec)
for m,d in [('Full',F),('E06',V)]:
 cfg=js(d/'selection.json');assert cfg['mode']=='epoch6'
 wt=d/'epoch6.pt'
 if m=='Full':assert torch.equal(load(wt),load(L/'epoch6.pt'))
 save(C/m/'selection.json',cfg|dict(hash=sha(wt),path=str(wt),seed=1,generator=sha(ck(1)),origin='historical'))
