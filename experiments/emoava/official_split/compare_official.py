"""Reconstruct Table 2 metrics at 16 common phases on the unfiltered released test split."""
import argparse
import csv
import hashlib
import json
from collections import Counter

import numpy as np
import torch
from run_official import RUN, SOURCE, explore, prepare, train_full
from paper_table2 import table2

METRICS = ('DoT','FgD','Diversity','MModality','Variation')


def inputs():
    texts = prepare.read('test','text')
    raw = prepare.read('test','exps')
    assert len(texts)==len(raw)==1500
    gold = np.stack([table2.resample(s) for s in raw])
    rng = np.random.default_rng(20261211)
    slots = rng.integers(10,size=len(texts))
    partners = (slots+rng.integers(1,10,size=len(texts)))%10
    null_slots = rng.integers(10,size=len(texts))
    return texts,gold,slots,partners,null_slots


def verify_splits():
    manifest = json.loads((RUN/'data_rows.json').read_text())
    stats = {}
    for split,expected in zip(prepare.SPLITS,(12000,1500,1500)):
        texts = prepare.read(split,'text')
        clips = prepare.read(split,'exps')
        rows = [r for r in manifest if r['split']==split]
        assert len(rows)==len(texts)==len(clips)==expected
        for i,(text,clip,row) in enumerate(zip(texts,clips,rows)):
            assert (i,text,hashlib.sha256(clip.tobytes()).hexdigest())==(row['index'],row['text'],row['sha'])
        stats[split] = dict(rows=len(rows),unique_texts=len(set(texts)))
    return stats


def reference_scores():
    texts, gold, slots, partners, _ = inputs()
    cteg = table2.cteg_sets(texts,gold,slots,partners,common_phases=True)
    ref = {'GT':dict(DoT=table2.all_pairs(gold),
                     FgD=float(np.linalg.norm(np.diff(gold,axis=1),axis=2).mean()),
                     Variation=float(gold.var(axis=1).mean()))}
    for name, entry in cteg.items():
        ref[name] = {k:entry['mean'][k] for k in METRICS}
    (RUN/'reference_16.json').write_text(json.dumps(ref,indent=2))


def export_native_reference(means):
    columns = ('model','source','Cppl',*METRICS)
    with (SOURCE/'results/table2_native.csv').open() as f:
        references = list(csv.DictReader(f))
    with (RUN/'table2_native.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for row in references:
            if row['source'].startswith('Xu et al.'):
                writer.writerow({col:row[col] for col in columns})
        for key,name in [('keep_v4','Mam-Reactor λ=4'),('keep_v16','Mam-Reactor λ=16'),
                         ('Mam-Reactor calibrated','Mam-Reactor calibrated')]:
            writer.writerow(dict(model=name,source='Official split retraining, 3 seeds, native 16 phases',**means[key]))


def summarize():
    splits = verify_splits()
    models = table2.mam_sets(*inputs())
    seeds, settings = {}, {}
    texts = Counter(prepare.read('test','text'))
    for seed in explore.SEEDS:
        path = explore.OUT/f'seed{seed}'
        fit = json.loads((train_full.HERE/f'seed{seed}/fit.json').read_text())
        assert all(v['unique_rows_per_epoch']==12000 for v in fit.values())
        settings[seed] = {arm:v['selected_epoch'] for arm,v in fit.items()}
        a = np.load(path/'spectrum_geometry_by_text.npz')
        counts = a['values'][:,a['keys'].tolist().index('n')].astype(int)
        assert dict(zip(a['texts'].tolist(),counts)) == dict(texts)
        seeds[seed] = json.loads((path/'spectrum_geometry.json').read_text())['test']
    reference = RUN/'reference_16.json'
    if not reference.exists():
        reference = SOURCE/'results/reference_16.json'
    rows = json.loads(reference.read_text())
    for arm,res in models.items():
        rows[arm] = {k:res['mean'][k] for k in METRICS}
    rows['Mam-Reactor calibrated'] = {k:np.mean([s['paper'][k] for s in seeds.values()]) for k in METRICS}
    # Count which train-defined modes are actually present among the official test references.
    geo = explore.LandmarkGeometry(explore.Geometry())
    texts_test, gold, *_ = inputs()
    okay = torch.from_numpy(gold[np.array(texts_test)=='Okay.']).cuda()
    with torch.inference_mode():
        vectors = explore.group_shape(geo.decode((okay-geo.mean)/geo.std))
        centers = torch.as_tensor(np.load(RUN/'prototype_init/training_prototypes.npz')['centers'],device='cuda')
        gt_labels = torch.cdist(vectors,centers).argmin(1).bincount(minlength=4).tolist()
    with (RUN/'comparison_16.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=('method',*METRICS))
        writer.writeheader()
        writer.writerows(dict(method=name,**vals) for name,vals in rows.items())
    report=dict(splits=splits, row_verification='All original indices, text and full native trajectory SHA-256 checked against the release in order.',
        protocol='All rows including cross-split overlaps. Frozen earlier architecture. Fresh anchors and query weights. Train-only TF-IDF/SVD, prototypes and calibration. Epoch selection on official dev. Same official test used in preceding exploratory work.',
        grid='Full trajectories linearly sampled at 16 equally spaced phases; 53 original coefficients. CTEG uses released checkpoint generations, one sampling run for each maximum length. All methods share query-slot draws (seed 20261211); Diversity uses 750 unconditional pairs. GT has no conditional or unconditional generator draws.',
        unavailable='Native teacher-forced Cppl is unavailable for a fixed-phase predictor. LM-Listener has paper-reported results only and cannot be rescored in this comparison without predictions.',
        paper='https://aclanthology.org/2025.emnlp-main.1374.pdf#page=7',
        mean=rows,three_seeds=list(explore.SEEDS), epochs=settings, final_per_seed=seeds,
        okay_test_ground_truth_counts=gt_labels,
        base_per_seed={n:{k:r['per_seed'][k] for k in METRICS} for n,r in models.items()})
    (RUN/'report.json').write_text(json.dumps(report,indent=2))
    export_native_reference(rows)
    print((RUN/'comparison_16.csv').read_text())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['reference','summarize'])
    args=parser.parse_args()
    train_full.setup()
    if args.stage=='reference':
        reference_scores()
    else:
        summarize()
