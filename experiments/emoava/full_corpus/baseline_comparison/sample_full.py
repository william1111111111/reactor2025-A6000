"""One sampling run of the released CTEG on every distinct official test text."""
import argparse
import os
from pathlib import Path
import sys
import torch

OUT = Path(__file__).resolve().parent
PILOT = OUT.parents[1]
sys.path.insert(0, str(PILOT/'paper_baseline'))
sys.path.insert(0, str(PILOT))
from sample_cteg import CachedTokenizer, generate, load_model, TranslatorContinue, BertTokenizer, HERE, DATA
from prepare import read

@torch.inference_mode()
def run(shard, shards):
    torch.set_num_threads(1)
    tokenizer = BertTokenizer.from_pretrained(str(HERE/'bert'), local_files_only=True)
    device = torch.device('cuda')
    model = load_model(argparse.Namespace(model=str(HERE/'model.chkpt')), device)
    tr = TranslatorContinue(model, 256, device, CachedTokenizer(tokenizer), 1.0, True, str(DATA)).eval().cuda()
    def encode(texts):
        tokens = tokenizer(texts, max_length=128, padding='max_length', truncation=True, return_tensors='pt')
        return tokens.input_ids.cuda(), tokens.attention_mask.cuda().bool()[:,None,:]
    # Check using the actual official serial decoder before production sampling.
    tr.max_seq_len = 12
    src = encode(['Okay.']*2)
    torch.manual_seed(42)
    ref = tr.serial_inference(*src).cpu()
    torch.manual_seed(42)
    for got, expected in zip(generate(tr,*src), ref):
        ends = torch.where(expected[1:].norm(dim=-1) < tr.threshold)[0]
        expected = expected if len(ends)==0 else expected[:int(ends[0])+1]
        torch.testing.assert_close(got,expected)
    tr.max_seq_len = 256
    texts = list(dict.fromkeys(read('test','text')))
    assert len(texts) == 1435
    dest = OUT/'samples'
    dest.mkdir(exist_ok=True)
    groups = [texts[i:i+4] for i in range(0,len(texts),4)]
    for index in range(shard,len(groups),shards):
        path = dest/f'block{index:03}.pt'
        if path.exists():
            continue
        block = groups[index]
        torch.manual_seed(420000 + index)
        predictions = generate(tr,*encode([t for t in block for _ in range(10)]))
        assert len(predictions) == 10*len(block)
        data = {t:[p.clone() for p in predictions[j*10:j*10+10]] for j,t in enumerate(block)}
        assert all(len(p) >= 1 and torch.isfinite(p).all() for tracks in data.values() for p in tracks)
        torch.save(data,path.with_suffix('.tmp'))
        os.replace(path.with_suffix('.tmp'),path)
        if (index//shards)%10 == 0:
            print('shard',shard,'block',index,'of',len(groups),flush=True)

if __name__ == '__main__':
    run(int(sys.argv[1]), int(sys.argv[2]))
