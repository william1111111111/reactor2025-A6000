import os,sys,json,time,fcntl,csv,subprocess,datetime
from pathlib import Path
root=Path.cwd()
def stamp():return datetime.datetime.now().astimezone().isoformat()
def run(name,status,source,out,*args):
 fn=root/'logs'/(name+'.json')
 def record(code):
  d=dict(task=name,status=status if code==0 else ('blocked' if code!=None else ''),phase='running' if code==None else 'ended',pid=os.getpid(),exit=code,start=start,end=stamp() if code!=None else '',seconds=time.time()-t,command=' '.join(args),input=source,output=out,gpu=os.getenv('CUDA_VISIBLE_DEVICES',''))
  with open('logs/ledger.lock','a') as lk:
   fcntl.flock(lk,fcntl.LOCK_EX)
   tmp=fn.with_suffix('.tmp');tmp.write_text(json.dumps(d));tmp.replace(fn)
   with open('tasks.tmp','w') as f:
    w=csv.DictWriter(f,fieldnames=d);w.writeheader();w.writerows(json.loads(p.read_text()) for p in sorted(Path('logs').glob('E*.json')))
   os.replace('tasks.tmp','tasks.csv')
 with open('logs/'+name+'.lock','a') as lk:
  fcntl.flock(lk,fcntl.LOCK_EX)
  if fn.exists() and json.loads(fn.read_text())['exit']==0 and Path(out).exists():return
  t=time.time();start=stamp();record(None)
  with open('logs/'+name+'.log','a') as f:
   rc=subprocess.call(args,stdout=f,stderr=subprocess.STDOUT)
  record(rc)
  if rc:sys.exit(rc)
if __name__=='__main__':run(*sys.argv[1:])
