"""Independent geometric check, text-agnostic prototype control, and Okay. case study."""
import csv
import io
import json
import os
import pickle
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.cluster.hierarchy import linkage, cut_tree
from sklearn.cluster import KMeans
from experiment import Samples, Anchor, QueryModel, costs, spread, ROOT, VARIANTS, SEEDS

from prepare import DATA
ASSETS=DATA/'okay77'
sys.path.insert(0,str(ASSETS))
from lbs import lbs

class LegacyArray:
    pass

class ModelReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module=='chumpy.ch':
            return LegacyArray
        if name=='_load_from_bytes':
            return lambda data: torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
        return super().find_class(module,name)

def load_asset(name):
    with (ASSETS/name).open('rb') as handle:
        return ModelReader(handle,encoding='latin1').load()

class Geometry:
    def __init__(self):
        a=load_asset('generic_model.pkl')
        def tensor(x):
            return torch.as_tensor(x,dtype=torch.float32,device='cuda')
        shape=load_asset('default_code_trevor_emoca2.pkl')['shape'].flatten().numpy()
        self.v=tensor(a['v_template']+np.einsum('ijk,k->ij',a['shapedirs'].x[:,:,:100],shape))
        self.d=tensor(a['shapedirs'].x[:,:,300:350])
        self.p=tensor(a['posedirs'].reshape(-1,36).T)
        self.j=tensor(a['J_regressor'].toarray())
        self.parents=torch.as_tensor(a['kintree_table'][0].astype('int64'),device='cuda')
        self.parents[0]=-1
        self.weights=tensor(a['weights'])
        lm=np.load(ASSETS/'landmark_embedding.npy',allow_pickle=True,encoding='latin1').item()
        self.tri=torch.as_tensor(a['f'][lm['full_lmk_faces_idx'][0]].astype('int64'),device='cuda')
        self.bary=tensor(lm['full_lmk_bary_coords'][0])
        self.faces=a['f'].astype('int32')
        z=np.load(ROOT/'data.npz')
        self.mean=tensor(z['mean'])
        self.std=tensor(z['std'])

    def decode(self, normalized,mesh=False):
        flat=(normalized*self.std+self.mean).reshape(-1,53)
        output=[]
        for b in flat.split(64):
            n=len(b)
            pose=b.new_zeros(n,15)
            pose[:,6:9]=b[:,50:]
            v,_=lbs(b[:,:50],pose,self.v.expand(n,-1,-1),self.d,self.p,self.j,self.parents,self.weights)
            geom=v if mesh else torch.einsum('nijf,ij->nif',v[:,self.tri],self.bary)
            output.append(geom*1000)
        return torch.cat(output).reshape(*normalized.shape[:-1],-1,3)

def as_regions(landmarks):
    regions=[range(17,27),range(36,48),range(48,68),range(4,13)]
    return torch.cat([landmarks[:,:,region]/np.sqrt(4*len(region)) for region in regions],dim=2)

def group_shape(landmarks):
    return as_regions(landmarks).flatten(1)/4

def dist_mm(p,y):
    return torch.cdist(group_shape(p),group_shape(y))
