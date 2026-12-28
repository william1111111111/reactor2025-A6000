from base import *
off=[]
for p in (B/'official').glob('*.py'):
 fn=('modules' if p.name=='post_processor.py' else 'metrics')+'/'+p.name
 a=M/'framework'/fn;b=P/'web_only_20261219/official/react2025/framework'/fn
 assert sha(a)==sha(b)==sha(p)
 off.append(dict(file=fn,local=str(a),official='https://raw.githubusercontent.com/reactmultimodalchallenge/baseline_react2025/4d26fc1e3cad8c0f85152d48f001e501059bf4dd/framework/'+fn,sha256=sha(p),equal=True))
assert len(off)==7
write(O/'diffs/official.csv',off)
old={r['id']:r for r in rows(V/'test_per_input.csv')}
new={r['id']:r for r in rows(F/'test_per_input.csv')}
assert len(old)==1250 and old.keys()==new.keys()
errors={k:max(abs(float(old[i][k])-float(new[i][k])) for i in old) for k in next(iter(old.values())) if k.startswith('diverse_q9_')}
assert max(errors.values())<1e-8
assert sha(V/'train_ids.csv')==sha(F/'train_ids.csv')
save(C/'reuse.json',dict(E06=errors,training_ids=sha(V/'train_ids.csv'),weights=sha(V/'epoch6.pt'),code={p:[sha(d/p) for d in (V,F)] for p in ('train.py','adjust.py','features.py','choose.py')}))
for s in ('train','val','test'):
 assert sha(C/f'{s}.csv')==js(C/'manifest.json')['inputs'][s]
 assert len(set(r['id'] for r in ids(s)))==len(ids(s))
for s in [1,2,3]:assert sha(ck(s))==js(C/'manifest.json')['weights'][str(s)]
for p in sorted((O/'scripts').glob('*.py')):compile(p.read_text(),p.name,'exec')
print('Official modules exact',len(off),'E06',errors)
