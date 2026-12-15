"""Fit eight motion prototypes and four Okay. evaluation centers on training sequences."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from scipy.cluster.hierarchy import linkage, cut_tree
from sklearn.cluster import KMeans
from sklearn.utils.extmath import randomized_svd
DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))
from experiment import Samples
from evaluate_sets import ASSETS, Geometry, group_shape
from prepare import OFFICIAL, ROOT

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    samples = Samples()
    geometry = Geometry()
    flagged_index = None if OFFICIAL else json.loads((ASSETS / 'index.json').read_text())[41]['index']
    groups = [[i for i in pool if samples.rows[i]['index']!=flagged_index] for pool in samples.multi]
    ids = np.concatenate(groups)
    assert all(samples.rows[i]['split']=='train' for i in ids)
    weights = np.concatenate([np.full(len(pool),1/len(pool)) for pool in groups])
    motion = samples.y[ids].cpu().numpy()
    geom = np.concatenate([group_shape(geometry.decode(samples.y[b])).cpu().numpy()
                           for b in np.array_split(ids, max(1,len(ids)//32))])
    # Evaluate on exactly the prior train-fitted Ward partition, with the same row order.
    okay_ids = [i for i in samples.groups['train']['Okay.'] if samples.rows[i]['index']!=flagged_index]
    positions = {int(i):k for k,i in enumerate(ids)}
    okay = np.array([positions[i] for i in okay_ids])
    ref = geom[okay]
    labels = cut_tree(linkage(ref, method='ward'), n_clusters=[4]).ravel()
    centers = np.stack([ref[labels==k].mean(0) for k in range(4)])
    if not OFFICIAL:
        assert np.bincount(labels).tolist()==[22,24,13,4]
    # Stable weighted PCA coordinates for turning a trajectory into a query embedding.
    flat = motion.reshape(len(ids),-1)
    mean = np.average(flat,weights=weights,axis=0)
    _,singular,basis = randomized_svd((flat-mean)*np.sqrt(weights[:,None]/weights.sum()),32,random_state=501)
    out = dict(centers=centers,train_ids=ids,weights=weights,okay_positions=okay,reference_labels=labels)
    for name,rows in [('global',np.arange(len(ids))),('okay',okay)]:
        # K=8 is determined by the eight explicit slots. Okay. clustering is independent
        # of the four-way scoring partition (no class labels enter these prototypes).
        subset_w = weights[rows]
        km = KMeans(n_clusters=8, n_init=20,random_state=501)
        lab = km.fit_predict(geom[rows],sample_weight=subset_w)
        prototypes = np.stack([np.average(motion[rows][lab==j],axis=0,weights=subset_w[lab==j]) for j in range(8)])
        coords = ((prototypes.reshape(8,-1)-mean)@basis.T)/np.maximum(singular,1e-8)
        coords /= np.maximum(np.linalg.norm(coords,axis=1,keepdims=True),1e-8)
        out.update({name+'_rows':rows,name+'_labels':lab,name+'_prototypes':prototypes.astype('float32'),
                    name+'_emb':coords.astype('float32')})
        print(name,np.bincount(lab).tolist(),flush=True)
    dest = ROOT/'prototype_init'
    dest.mkdir(exist_ok=True)
    np.savez(dest/'training_prototypes.npz',**out)
    (dest/'fit_manifest.json').write_text(json.dumps({
        'distinct_training_texts':len(groups),'global_training_sequences':len(ids),
        'okay_training_sequences':len(okay),'old_qc_excluded_train_index':flagged_index,
        'scoring_cluster_sizes':np.bincount(labels).tolist(),
        'global_text_weight':'equal, then equal within each text',
        'held_out_records_used_to_fit_prototypes':0},indent=2))
if __name__=='__main__':
    main()
