from base import *
import re
tim=js(C/'timing.json')
assert len(tim)==9 and all(x['n']==1250 and x['split']=='test' and x['index']=='1' for x in tim)
ns=np.array([int(r['frames']) for r in ids('test')])
out=[]
for m in ('Baseline','Linear','Full'):
 a=[r for r in tim if r['config']==m]
 assert [r['run'] for r in a]==[1,2,3]
 n=ns//750+1
 if m!='Baseline':n=np.where(ns<=750,n,(ns-750+374)//375+1)
 r=a[0]|dict(run='median')|{k:np.median([x[k] for x in a]) for k in ('seconds','ms_input','allocated_GiB','reserved_GiB')}
 print(m,r['seconds'],r['ms_input'],r['allocated_GiB'],n.sum())
 for b in a+[r]:
  out.append(b|dict(windows_sum=n.sum(),windows_mean=n.mean(),windows_min=n.min(),windows_p50=np.median(n),windows_p95=np.percentile(n,95),windows_max=n.max(),params=6 if m=='Full' else 0))
write(T/'efficiency.csv',out)
exp=[]
for s in range(1,4):
 for split in ['train','val']:
  a=js(B/f'{split}{s}/complete.json')
  assert a['generator']==sha(ck(s)) and a['ids']==sha(C/f'{split}.csv')
  exp.append(dict(split=split,seed=s,config='cache',n=a['n'],new=a['new'],seconds=a['seconds'],allocated_GiB=a['allocated'],reserved_GiB=a['reserved'],origin='inferred'))
perm={}
for m in ('E03','E04','E05','E09','E10'):
 a=js(B/m/'done.json')
 perm[m]=re.findall(r'^[1-6] ([a-f0-9]{64}) ',(O/f'logs/{m}_fit.log').read_text(),re.M)
 assert len(perm[m])==6 and load(B/m/'epoch6.pt').numel()==6
 exp.append(dict(split='train',seed=a['seed'],config=m,n=2750,new=6,seconds=a['seconds'],allocated_GiB=a['allocated'],reserved_GiB=a['reserved'],origin='trained'))
assert len(set(map(tuple,perm.values())))==1
save(C/'permutations.json',perm)
write(T/'training_cost.csv',exp)
text(O/'timing_protocol.md','''# TEST 计时协议

RTX A6000 物理卡 1，FP32，禁用 TF32。每轮依次测 Baseline、Linear、Full，各三轮。每次先用索引 0、14、40 预热，CUDA 同步、重置峰值、遍历全部 1,250 条、同步结束。逐列取中位数。计时排除模型构建、输入文件加载及预处理、保存、评估和 GT。包括分块、CPU/GPU 传输、网络、CPU 三角融合、取整和适用的六参数校准。未使用预计算输出加速计时。首轮 Linear 在内存中保留张量引用，结束后另存供按输入验证。任务 E07_val 在任务书切换时沿用了旧调度名，实际脚本和九份原始日志均为 TEST。

Baseline 实际前向窗口为 floor(T/750)+1，整除时包含一个全填充块。Linear 与 Full 在 T≤750 走相同路径，否则为 ceil((T−750)/375)+1，末窗对齐末端。33.59 G 仅为单个 750 帧窗口的受支持算子估计。历史生成器 44 轮训练 27.26 分钟、VAL 基线 21.09 秒（18.46 ms/input，0.52 GiB）仅作背景。

training_cost.csv 分开记录构建缓存和六轮校准。new 在缓存行指新增输入数，在训练行指新增轮次。计时见 build.py 与 fit.py，训练计时覆盖初始化、优化器准备、缓存读取和训练，包含轮间检查点和同步。Full 与 E06 沿用旧权重，未为计时重训。
''')
