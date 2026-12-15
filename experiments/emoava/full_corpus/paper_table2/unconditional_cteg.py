"""Reproduce EmoAva's -uncondition (zero token IDs and false attention mask)."""
import argparse
from pathlib import Path
import sys
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/'baseline_comparison'))
from sample_full import HERE, DATA, CachedTokenizer, TranslatorContinue, load_model, BertTokenizer, generate

@torch.inference_mode()
def main(shard):
    torch.set_num_threads(1)
    tokenizer = BertTokenizer.from_pretrained(str(HERE/'bert'), local_files_only=True)
    model = load_model(argparse.Namespace(model=str(HERE/'model.chkpt')),torch.device('cuda'))
    tr = TranslatorContinue(model,256,torch.device('cuda'),CachedTokenizer(tokenizer),1.,True,str(DATA)).cuda().eval()
    cache = OUT/'unconditional'
    cache.mkdir(exist_ok=True)
    for start in range(40*shard,1500,160):
        n = min(40,1500-start)
        torch.manual_seed(351000 + start)
        tokens = torch.zeros(n,128,device='cuda',dtype=torch.long)
        mask = torch.zeros(n,1,128,device='cuda',dtype=torch.bool)
        tracks = generate(tr,tokens,mask)
        assert all(torch.isfinite(t).all() and len(t)>=1 for t in tracks)
        torch.save([t.clone() for t in tracks],cache/f'{start:04d}.pt')

if __name__=='__main__':
    main(int(sys.argv[1]))
