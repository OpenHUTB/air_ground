"""Start random-initialized ViT-S/16 masked-reconstruction pretraining on ten CVMHT groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
from common import ROOT,read
from training_engine import run_pretrain


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/pretrain.json')
    parser.add_argument('--device',choices=['cuda','cpu'])
    parser.add_argument('--check',action='store_true',help='Forward/backward check only (CPU by default, or --device cuda); no optimizer update or training checkpoint')
    parser.add_argument('--check-output',type=Path,help='Save the check to a separate JSON file (requires --check)')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--batch-size',type=int)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--workers',type=int)
    args=parser.parse_args();cfg=read(args.config)
    for key in ['batch_size','epochs','workers']:
        value=getattr(args,key)
        if value is not None:cfg[key]=value
    if args.check and args.resume:parser.error('--check cannot be combined with --resume')
    if args.check_output is not None and not args.check:parser.error('--check-output requires --check')
    if cfg['batch_size']<1 or cfg['epochs']<1 or cfg['workers']<0 or cfg['accumulation_steps']<1:
        parser.error('Invalid training settings')
    if not 0 <= cfg['warmup_epochs'] < cfg['epochs'] and cfg['epochs'] > 1:
        parser.error('warmup_epochs must be smaller than epochs; edit the config when shortening training')
    if not (ROOT/'data/dataset_split.json').exists():
        from prepare_data import main as prepare
        prepare()
    run_pretrain(args,cfg)


if __name__=='__main__':main()
