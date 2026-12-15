"""EmoAva table 2 reconstruction on all 1,500 released test records."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.special import ndtr
import torch

HERE = Path(__file__).resolve().parent
FULL = HERE.parent
PILOT = FULL.parent
sys.path.insert(0,str(FULL))
from eval_full import resample, read
from train_full import setup, load_warm, QueryModel, Anchor, CenteredModel, PILOT as MODEL_ROOT

SEEDS = (11,22,33)
COUNT = 1500


def pair_gap(a, b):
    n = min(len(a),len(b))
    return np.linalg.norm(a[:n]-b[:n],axis=1).mean()


def all_pairs(seqs):
    # Eq. 15 with the same framewise L2 distance as used for the two pair metrics.
    lengths = np.array([len(s) for s in seqs])
    order = np.argsort(-lengths)
    lens = lengths[order]
    pad = np.zeros((len(seqs), lens[0], 53), np.float32)
    for i,j in enumerate(order):
        pad[i,:lens[i]] = seqs[j]
    x = torch.from_numpy(pad).to(device='cuda',dtype=torch.float64)
    pair_weight = torch.as_tensor(1/np.minimum.outer(lens,lens),device='cuda')
    total = x.new_zeros(())
    for t in range(lens[0]):
        n = int((lens>t).sum())
        if n < 2:
            break
        dist = torch.cdist(x[:n,t],x[:n,t])
        total += (dist*pair_weight[:n,:n]).triu(1).sum()
    return float(2*total/(len(seqs)*(len(seqs)-1)))


def cppl_entropy(pred, gt):
    # The official evaluator uses a *difference* of two multivariate CDFs,
    # evaluated here using the exact diagonal covariance factorization.
    error = gt.astype(np.float64)-pred
    high = ndtr((error+.8)/.2).prod(axis=-1)
    low = ndtr((error-.8)/.2).prod(axis=-1)
    return -np.log2(np.maximum(high-low,1e-10))


def sample_metrics(chosen, second, null, gold16):
    assert len(chosen)==len(second)==len(null)==COUNT
    return dict(
        DoT=all_pairs(chosen),
        FgD=np.array([np.linalg.norm(np.diff(x,axis=0),axis=1).mean() if len(x)>1 else 0. for x in chosen]),
        Variation=np.array([x.var(axis=0).mean() for x in chosen]),
        MModality=np.array([pair_gap(a,b) for a,b in zip(chosen,second)]),
        Diversity=np.array([pair_gap(a,b) for a,b in zip(null[::2],null[1::2])]),
        phase16_cross_entropy=cppl_entropy(np.stack([resample(s) for s in chosen]),gold16).mean(1))


def summarize(runs):
    means, by_seed, se = {}, {}, {}
    rng = np.random.default_rng(81236)
    for k in runs[0]:
        values = np.asarray([r[k] for r in runs],dtype=np.float64)
        per_seed = values.reshape(len(runs),-1).mean(1)
        by_seed[k] = per_seed.tolist()
        means[k] = float(per_seed.mean())
        if values.ndim>1:
            across_models = values.mean(0)
            index = rng.integers(0,len(across_models),size=(1000,len(across_models)))
            se[k] = float(across_models[index].mean(1).std(ddof=1))
    means['Cppl_phase16_diagnostic'] = float(2**means.pop('phase16_cross_entropy'))
    return dict(mean=means,per_seed=by_seed,bootstrap_se=se)


def choose(rows, slot):
    return rows[np.arange(len(rows)),slot]


@torch.inference_mode()
def mam_sets(texts, ground16, slots, partner, null_slots):
    encoder = joblib.load(MODEL_ROOT/'text_encoder.joblib')
    input_features = torch.from_numpy(encoder.transform([*texts,'']).astype('float32')).cuda()
    input_features /= input_features.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    assert input_features[-1].abs().max()==0
    arrays = np.load(MODEL_ROOT/'data.npz')
    mean, std = [torch.as_tensor(arrays[k],device='cuda') for k in ('mean','std')]
    results = {}
    for arm in ('keep_v4','keep_v16'):
        runs = []
        for seed in SEEDS:
            net = QueryModel(Anchor()).cuda()
            net.load_state_dict(torch.load(MODEL_ROOT/'full_corpus'/f'seed{seed}'/f'{arm}.pth',weights_only=True))
            model = CenteredModel(net,load_warm(seed)).eval()
            all_y = torch.cat([model(batch)*std+mean for batch in input_features.split(48)]).cpu().numpy()
            y, null = all_y[:-1], all_y[-1]
            assert y.shape==(COUNT,10,16,53) and np.isfinite(all_y).all()
            metrics = sample_metrics(choose(y,slots),choose(y,partner),null[null_slots],ground16)
            # Exact expectation of the two null draws and the distinct-query text pairs.
            distances = np.array([[pair_gap(a,b) for b in null] for a in null])
            metrics['null_pair_exact_expectation'] = float(distances.mean())
            i,j = np.triu_indices(10,1)
            # Process in small blocks instead of materializing all text-pair trajectories.
            gaps = [np.linalg.norm(block[:,i]-block[:,j],axis=-1).mean(axis=(1,2))
                    for block in np.array_split(y,30)]
            metrics['distinct_query_exact_expectation'] = float(np.concatenate(gaps).mean())
            runs.append(metrics)
        results[arm] = summarize(runs)
    return results


def real_outputs(tracks, limit):
    return [(s[1:limit-1] if len(s)>1 else s).numpy() for s in tracks]


def cteg_sets(texts, gold16, slots, partner, common_phases=False):
    # Only two conditional draws enter Table 2 for each text. Read each block once.
    grouped = {}
    for f in sorted((FULL/'baseline_comparison/samples').glob('block*.pt')):
        group = torch.load(f,map_location='cpu',weights_only=True)
        assert not grouped.keys() & group.keys()
        grouped.update(group)
    assert len(grouped)==len(set(texts))==1435
    draws = [grouped[t][s] for t,s in zip(texts,slots)]
    others = [grouped[t][s] for t,s in zip(texts,partner)]
    null = []
    for f in sorted((HERE/'unconditional').glob('*.pt')):
        null.extend(torch.load(f,map_location='cpu',weights_only=True))
    assert len(null)==COUNT
    out = {}
    for limit in (64,256):
        pools = [real_outputs(tracks,limit) for tracks in (draws,others,null)]
        if common_phases:
            pools = [np.stack([resample(t) for t in pool]) for pool in pools]
        scores = sample_metrics(*pools,gold16)
        out[f'CTEG{limit}'] = summarize([scores])
    return out
