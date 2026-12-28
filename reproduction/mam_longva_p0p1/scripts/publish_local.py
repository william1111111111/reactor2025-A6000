from base import *
from collections import defaultdict
stats=['FRC','FRD','FRDiv','FRVar','FRSyn']
def rd(k):return rows(T/f'{k}.csv')
def fmt(x,k):
 try:v=float(x)
 except ValueError:return x
 if k in ('dtw','extra_pairs','extra_Full','seed','epoch','n','sessions','q','run','valid_pairs','valid','windows_sum','draws','zero'):return x
 if k=='FRD' or k in ('FRSyn','lag','delta','low','high','seconds','ms_input','reduction_pct'):return f'{v:.2f}'
 if k in ('FRDiv','FRVar') and v and abs(v)<.001:return f'{v:.6f}'
 return f'{v:.4f}'
def tex(x):
 return x.replace('_',r'\_').replace('<=',r'$\leq$').replace('>',r'$>$')
def show(k,cols,rs=None):
 if rs is None:rs=rd(k)
 lines=[cols]+[[fmt(r[x],x) for x in cols] for r in rs]
 names={'config':'Model','seed':'Seed','epoch':'Epoch','bin':'Frames','reduction_pct':'Drop (\\%)','allocated_GiB':'Alloc. (GiB)','reserved_GiB':'Res. (GiB)','ms_input':'ms/input','delta':r'$\Delta$','below_anchor':'Below','FRDiv':r'FRDiv$\uparrow$','FRVar':r'FRVar$\uparrow$','FRC':r'FRC$\uparrow$','FRD':r'FRD$\downarrow$','cover':r'GT $\to$ set','distinct':'Distinct','hung':'Assignment','q':'Query','E':'Residual fraction','origin':'Source'}
 latex=[r'\begin{tabular}{'+'l'+'r'*(len(cols)-1)+'}',r'\toprule']
 for i,row in enumerate(lines):
  latex.append(' & '.join(names.get(x,tex(x)) if not i else tex(x) for x in row)+r' \\')
  if not i:latex.append(r'\midrule')
 text(T/f'{k}.tex','\n'.join(latex+[r'\bottomrule',r'\end{tabular}','']))
 lines.insert(1,['---']*len(cols))
 return '\n'.join('| '+' | '.join(rr)+' |' for rr in lines)
def index():
 old=O/'inventory.csv';p=C/'initial_inventory.csv'
 if not p.exists():text(p,old.read_text())
 inv=rows(p)
 manifest=js(C/'manifest.json')
 for m,s in js(O/'plan.json')['seeds'].items():
  z=js(C/m/'selection.json')
  for split,task,action,asset in [('train','fit','trained',Path(z['path']).parent),('val','lock','reevaluated',C/m/'selection.json'),('test','score','reevaluated',T/('test_ablation.csv' if s==1 else 'seeds.csv'))]:
   inv.append(dict(task=m,split=split,seed=s,config=m,asset=str(asset),generator=str(ck(s)),hash=sha(ck(s)),n={'train':2750,'val':1142,'test':1250}[split],decision='reused' if m in ('Full','E06') else action,version=manifest['ref'],input_digest=manifest['inputs'][split],protocol=manifest['protocol'] if split!='train' else 'paired 512 points',calibration=z['path'],calhash=z['hash'],evidence=str(C/m/'selection.json'),dependencies={'train':'TRAIN cache','val':'epoch2/4/6','test':'VAL selection'}[split],complete=True,gap='none'))
 for s in (1,2,3):
  v=js(C/f'predictions{s}.json');w=js(C/['Full','E09','E10'][s-1]/'selection.json')
  inv.append(dict(task=['E07','E09','E10'][s-1],split='test',seed=s,config=v['layout'],asset=v['path'],generator=str(ck(s)),hash=sha(ck(s)),n=1250,decision='inferred',version=manifest['ref'],input_digest=v['ids'],protocol=manifest['protocol'],calibration=w['path'] if s>1 else 'NA',calhash=w['hash'] if s>1 else 'NA',dependencies='VAL selection' if s>1 else 'timing Linear',complete=True,gap='none'))
 for e,path in [(2,'length_bins'),(7,'efficiency'),(8,'anchor_check'),(11,'synchrony'),(12,'queries'),(12,'coverage'),(13,'trajectory'),(14,'bootstrap'),(15,'VA1')]:
  inv.append(dict(task=f'E{e:02d}',split='test',seed=1,config=path,asset=str(T/f'{path}.csv'),generator=str(ck(1)),hash=sha(ck(1)),n=3 if e==15 else 1250,decision='recomputed_stats' if e in (2,13,14,15) else 'inferred' if e==7 else 'reevaluated',version=manifest['ref'],input_digest=manifest['inputs']['test'],protocol=manifest['protocol'],calibration=getfull['path'],calhash=getfull['hash'],dependencies='see tasks.csv',complete=True,gap='none'))
 for r in inv:
  r.setdefault('complete',True);r.setdefault('gap','none');r.setdefault('dependencies','history')
 write(old,inv)
getfull=js(C/'Full/selection.json')
def render():
 v=js(C/'verified.json');assert v['complete']
 index()
 main=show('test_main',['config','n']+stats)
 abl=show('test_ablation',['config','epoch','origin']+stats[:4])
 length=show('length_bins',['bin','n','sessions','config']+stats[:4]+['delta'],[r for r in rd('length_bins') if r['config']!='Diverse' and r['comparator']!='Linear'])
 speed=show('efficiency',['config','seconds','ms_input','allocated_GiB','reserved_GiB','windows_sum'],[r for r in rd('efficiency') if r['run']=='median'])
 seeds=show('seeds',['seed','config','epoch']+stats[:4])
 for name in ('val_ablation_epochs','val_ablation_selected','val_seed_epochs','val_seed_selected'):show(name,['seed','config','epoch','selected']+stats[:4])
 show('val_main',['config','n']+stats[:4])
 show('training_cost',['split','seed','config','n','seconds','allocated_GiB','reserved_GiB'])
 qs=show('queries',['config','q','CCC','FRD','below_anchor','support','realized'])
 cv=show('coverage',['config','FRDiv','cover','distinct','hung'])
 sy=show('synchrony',['config','group','valid_pairs','peak','lag','FRSyn_q0'])
 tr=show('trajectory',['config','valid','E','zero'])
 bs=show('bootstrap',['config','delta','low','high'])
 ac=show('anchor_check',['group','n','exact','max_abs'])
 a=rd('accounting');extra=sum(int(x['extra_pairs']) for x in a)
 mem=sum(js(p)['bytes'] for p in C.glob('retired_*.json'))/2**30
 tab=show('accounting',['stage','split','n','dtw','worker_seconds','elapsed_seconds'])
 text(O/'REPORT.md',f'''# Mam-Reactor LongVA 补实验 · MARS TEST

### TEST 主结果

{main}

主表沿用历史 seed 1，按完整 ID 重汇总。Full 相对 Baseline 的 FRD 下降 14.44，FRC 上升 0.0704。FRDiv 和 FRVar 同时下降。Diverse 为历史 Diverse q9，即 E06。FRD 越低越好。FRSyn 仅使用 q0，参见 E11。

### TEST 校准损失消融

{abl}

仅 VA 趋势的 FRD 最低（146.88），仅 DTW 的 FRC 最高（1.0636）。与 E04 相比，Full 的 FRC 高 0.0090，FRD 高 1.86。Full 相比 E05 的 FRD 仅低 0.26，现有结果不足以说明长度加权有显著优势。保留预定 Full，未按 TEST 排名换模。

同一 seed 1、同一采样、6 轮、每行 1,250 条。E06 无新增项，E03 仅分组 DTW，E04 仅 VA 趋势，E05 两项且不加长序列权重，Full 两项且 T>1500 的新增项加倍。historical 为核验复用，new 为本轮训练后首个锁定 TEST 结果。

### TEST 长度分层

{length}

delta 是相对同桶 Baseline 的配对 FRD 差。CSV 另列 Full 相对 Linear 及全部相对降幅。T≤750、751–1500、T>1500 分别有 120、200、930 条，按 n 加权复原全量。T>1500 时 Full 相比 Linear 降低 13.42，相比 Baseline 降低 16.74。

### TEST 效率

{speed}

每种配置 3 次独立端到端推理的逐列中位数。窗口数含实际传入的填充块，详见 [计时说明](timing_protocol.md)。

### TEST 三种子与配对差

{seeds}

每个种子 1,250 条，差值取 Full 减同种子 Baseline。sd 为三个种子的样本标准差。**三个存档生成器共享 seed 1 的 channel3 初始化，区别来自末段 P4 和各自的六参数校准。** 这组实验只支持对该条件下稳定性的判断。seed 2/3 的设置 A、均匀赋权和来源见 paper9_cases.py、va3/config.json、verified.json 与 inventory.csv。

## 证据和口径

- E01 已完成。对照 c640d9f330ad45ee31093c90ec944782d5a3f66b，Test_bag 逐文件核对见 diffs/reference.csv。旧工程 HEAD a999dc0 的已有改动保留。官方 4d26fc1e3cad8c0f85152d48f001e501059bf4dd 的 7 个评估及后处理文件与本机一致。加速路径在三组 129 帧小样本上和官方 FRC、FRD 交叉核对，结果见 diffs/official_check.csv。历史网页的另一检查点未混入。
- VAL 为 571 对双向输入、1,142 条、81,770 个输入参考组合。TEST 为 1,250 条、97,826 个组合。按角色、session、clip 对齐，取对侧同会话全体参考，逐 ID 按官方后处理和 1234 派生种子对齐。复用 coreset_long/cache 中共享的对齐 GT，未用其他方法的输出。逐条复核 Baseline FRC 最大差为零。每条候选独立取最大 CCC、最小分组 DTW，两项允许不同参考，十条求和后跨输入平均。评估用全长、无长度归一化的 DTW。训练损失单独处理。
- E02 历史逐输入重统计。Baseline 为原始 750 帧非重叠推理，Linear 采用 750/375 三角融合并对齐末窗，Full 在融合后只校准长序列 q1–q9。残差及风格系数 0.95，AU、VA、EX 倍率 1.8、0.4、1.6。现有 TEST 曾用于历史评估，本轮未根据其表现更改配置。历史 VAL 和原机制消融只作背景。
- E03–E06 及 E09–E10 已完成。复用 3 个冻结生成器和 2 条历史校准轨迹。新增 5 条六参数训练，未重训生成器。每个种子从 3,320 条 TRAIN 筛得双侧长度均超过 750 的 2,750 条配对输入。每条均匀采样 512 帧。零初始化，RNG 1，Adam 0.003，batch 16。保留原始 MSE、CCC、keep、preserve 和 1.08 倍方差目标。新增 DTW 系数 0.3，分组权重 1/15、1、1/8 后除以 √512，32 块 VA 趋势系数 0.5。批序一致及梯度检查见 configs/permutations.json 和 loss.json。E06 的历史 TEST 五项指标与归档各行完全一致。
- 只在 VAL 比较 2、4、6 轮，FRC≥1.05、FRDiv 在 [0.145,0.155] 的可行项优先，随后取最低 FRD。无可行项时先比较原脚本的相对违反量，再按 FRD、较高 FRC 和较早 epoch 排序。无 FRD 硬阈值。锁定文件为 configs/各配置/selection.json。val_ablation_epochs、val_seed_epochs 与对应 selected 表单列。seed 2/3 历史 VAL Baseline 分别为 1.0744 / 139.75 和 1.0744 / 139.80。
- E07 为同卡新增测量，训练和缓存峰值见 tables/training_cost.csv。单窗算量不能直接当成长序列算量。

### E08 一致性

{ac}

长序列仅比较融合后的 q0，短序列比较全部候选。750 帧子集计入短序列。

### E11 全候选同步性

{sy}

两侧 AU 取整，−49 到 49 帧，重叠至少 3 帧且双方通道方差均超过 1e−12，平均有限 Pearson，同峰取最小 lag。先对输入内候选平均，再跨输入平均；无有效峰才排除，本次没有排除。lag 为绝对值。官方 FRSyn 为单候选边界值。较小绝对滞后本身不能证明更自然。

### E12 全会话逐候选与覆盖

{cv}

**候选更接近各自最近的参考，但覆盖面收窄。** Full 的反向距离由 18.35 升至 19.14，平均命中的不同参考数由 6.41 降至 4.25。混合查询在 99/1,250 个输入上的 FRD 严格低于全部八个显式查询，其中 15 个输入还同时有更高的 CCC。这与 Baseline 的 226 和 26 个输入有差别。

cover 为每个 GT 到最近候选的 FRD 在输入内平均后再跨输入平均。distinct 为十个最近参考的不同索引数。hung 为矩形匈牙利配对均值。与固定十参考协议分开。

{qs}

below_anchor 为最佳 CCC 严格低于本输入 q0 的比例。support 按未对齐的对侧 GT 的平均表情向量主类别计算是否存在该类，realized 为生成主类别命中率，仅定义于 q1–q8。q9 为混合查询。十个查询的 CCC、FRD 分别求和已与主表逐输入核对。

### E13 非仿射分析

{tr}

q1–q8 的 56 个有向对，在 VA 和表情共十通道上做带截距拟合。常量自变量用目标均值。每输入先汇总残差平方和及去均值目标能量再相除，最后取均值。残差比例度量仿射拟合的局限，不能直接衡量恰当性。

### E14 配对会话重采样

{bs}

历史逐输入 FRD，23 个 TEST 会话成组有放回抽取，保留双向和重复，按抽中输入总数加权。沿用 paper9_report.py 的 RNG 2026，10,000 次，百分位 95% 区间。负值表示 Full 的距离更低。

### E15 时间轨迹

预先固定 q1，在 T>1500 的样本中按 25%、50%、75% 分位依次选不同会话，距离相同按 ID。选中 2,103、2,793、4,045 帧。配对 GT 仅作示例，端点线性插值。原帧号从零计，实线标 750 边界，虚线标其他融合起点。见 [图一](figures/VA1.pdf)、[图二](figures/VA2.pdf)、[图三](figures/VA3.pdf)，对应 PNG 和 tables/VA*.csv。

## 计算与恢复

{tab}

共 {v['dtw_pairs']:,} 个新增候选与 GT 距离，每个含三组 DTW。按成功写入的唯一分片计，不含训练、微型核验或中断未落盘的计算。其中 {extra:,} 个为任务切换前已启动的 VAL 进程额外核验 Full 的非锚点距离，不参与新选模。worker_seconds 为工作进程累计时间，elapsed_seconds 为各阶段首尾跨度，重叠阶段不可相加。GPU 6 辅助进程 E12_dist_6 因其他任务使用主动退出，分片由其他进程接管，无缺项。旧调度名 E07_val 的实际输入是 TEST。

常规新增前向包括 TRAIN 8,250 条、VAL 3,426 条、seed 2/3 TEST 各 1,250 条非重叠及各 1,130 条长序列融合，短序列共用。seed 1 TEST 使用已有 Baseline 和计时首轮 Linear 的原始输出，不另跑融合。计时独立 9 × 1,250 条，另各预热 3 条。验收后清理本轮 TRAIN、VAL 临时张量 {mem:.2f} GiB，保留三套 TEST 复核所需预测（详见 configs/predictions*.json，未打包）、历史资产、校准权重和优化器断点、逐输入结果与 GT 反向最小距离。原数值见各 CSV，配置和路径见 inventory.csv，工作记录见 tasks.csv。无待补实验。

同机恢复可运行 `bash {O}/scripts/resume.sh`。状态查看用 `cd {O} && python3 scripts/status.py`。本地小包不含数据、权重、预测和运行库，依赖原服务器工程与已授权数据。未改论文，未提交或上传。
'''.replace('；','，'))
if __name__=='__main__':render()
