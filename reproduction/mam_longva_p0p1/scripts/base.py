import os,sys,time,json,csv,hashlib,random,math,subprocess,fcntl,statistics
from pathlib import Path
import numpy as np,torch
O=Path(__file__).resolve().parents[1];R=O.parents[1];P=O.parent;B=O/'large';T=O/'tables';C=O/'configs'
L=R/'Test_bag/Mam-Reactor-LongVA';M=(R/'mam_reactor').resolve();D=M.parent/'data';H=R/'mam_reactor_rebuttal/mars_gt10_long';A=R/'coreset_reactor/reports/full_sequence_bidir_allgt_20261018/arrays'
F=P/'mam_q9_longva';V=P/'mam_q9_diverse';W=R/'Test_bag/Mam-Reactor-TEST'
sys.path[:0]=list(map(str,[L,W,M,R/'coreset_reactor',P/'TEST1250_all_session',R/'mam_reactor_rebuttal/session_gt8']))
import predict as pr,forward as fw,adjust
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
def folder(s):return H/('full3320_1' if s==1 else f'paper9/A-balanced_{s}')
def ck(s):return W/'checkpoints/model.safetensors' if s==1 else next((folder(s)/'va3').glob('*.pth'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(p.open()))
def tmp(p):
 p.parent.mkdir(exist_ok=True,parents=True);return p.with_suffix('.tmp'+str(os.getpid()))
def text(p,t):
 f=tmp(p);f.write_text(t);f.replace(p)
def save(p,v):text(p,json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1))
def write(p,r):
 f=tmp(p)
 with f.open('w') as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for a in r for k in a)),restval='NA');w.writeheader();w.writerows(r)
 f.replace(p)
def dump(p,v):
 f=tmp(p);torch.save(v,f);f.replace(p)
def load(p):return torch.load(str(p),weights_only=True,map_location='cpu',mmap=True)
def model(s):
 assert sha(ck(s))==js(C/'manifest.json')['weights'][str(s)]
 if s==1:return fw.load_model()
 c=torch.load(ck(s),weights_only=False,map_location='cpu')
 return fw.from_state(c['anchor_model_config'],c['emotion_query_model_config'],c['state_dict']).cuda()
def hist(i):return js(folder(1)/'all_session/rows'/f'{i:04d}.json')
def ids(split):return rows(C/(split+'.csv'))
def gt(i,key):
 z=load(A/f'{i:04d}.pt');assert z['clip_id']==key;return z['targets']
