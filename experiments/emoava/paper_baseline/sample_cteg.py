"""Generate from the released CTEG checkpoint without access to target expressions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import BertTokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'official/src'))
from translate import load_model
from transformer.Translator import TranslatorContinue
from prepare import DATA

class CachedTokenizer:
    """All decoder rows contain the same dummy tokens. Cache the official tokenizer's result."""
    def __init__(self,tokenizer):
        self.tokenizer=tokenizer
        self.cache={}
    def __call__(self,texts,**kwargs):
        assert all(t==texts[0] for t in texts)
        key=(texts[0],tuple(sorted(kwargs.items())))
        if key not in self.cache:
            self.cache[key]=self.tokenizer([texts[0]],**kwargs)['input_ids']
        return {'input_ids':self.cache[key].expand(len(texts),-1)}

@torch.inference_mode()
def generate(translator,src,mask):
    # Matches serial_inference; stop when every row has crossed the official EOS threshold.
    enc,seq=translator._get_init_state(src,mask)
    lengths=torch.full((len(src),),-1,device=src.device,dtype=torch.long)
    for step in range(2,translator.max_seq_len):
        out=translator._model_decode(seq,enc,mask)[:,-2:-1,:]
        seq=torch.cat([seq[:,:-1],out,seq[:,-1:]],dim=1)
        finished=(lengths<0)&(out[:,0].norm(dim=-1)<translator.threshold)
        lengths[finished]=step-1
        if bool((lengths>=0).all()):break
    raw=seq[:,1:-1].cpu()
    return [row[:end] if end>=0 else row for row,end in zip(raw,lengths.cpu().tolist())]
