"""Train the Lite ViT backbone or fine-tune the complete Lite on CVMHT_AAAI20."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
from common import ROOT,read
from training_engine import run_finetune


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--backbone',type=Path,help='ViT-S/16 state dict')
    parser.add_argument('--stan',type=Path,help='Completed synthetic STAN-FC pretraining checkpoint')
    parser.add_argument('--vit-pretrain',action='store_true',help='Train ViT with the original appearance consistency losses')
    parser.add_argument('--freeze-vit',action='store_true',help='Reproduce the frozen-backbone Lite control')
    parser.add_argument('--unfreeze-last-blocks',type=int,help='Number of ViT blocks to train, from 1 to 12')
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--workers',type=int)
    parser.add_argument('--device',choices=['cuda','cpu'])
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    if args.check and args.resume:parser.error('--check cannot be combined with --resume')
    if args.vit_pretrain and (args.stan is not None or args.freeze_vit):
        parser.error('--vit-pretrain trains ViT alone and cannot use --stan or --freeze-vit.')
    if args.freeze_vit and (args.stan is None or args.unfreeze_last_blocks is not None):
        parser.error('--freeze-vit requires --stan and cannot use --unfreeze-last-blocks.')
    lite = args.vit_pretrain or args.stan is not None
    config_name = 'lite_finetune.json' if lite else 'finetune.json'
    cfg=read(args.config or ROOT/'configs'/config_name)
    if args.vit_pretrain:
        cfg['epochs'] = cfg['vit_pretrain_epochs']
    if args.freeze_vit:
        cfg['amp'] = False
    for key in ('epochs', 'workers', 'unfreeze_last_blocks'):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if cfg['epochs'] < 1 or cfg['workers'] < 0 or cfg['accumulation_steps'] < 1:
        parser.error('Expected positive epochs and accumulation steps, and nonnegative workers.')
    if lite and args.backbone is None:
        parser.error('Supply --backbone with the ViT-S/16 initialization weights.')
    if lite and not args.freeze_vit and not 1 <= cfg['unfreeze_last_blocks'] <= 12:
        parser.error('Expected --unfreeze-last-blocks between 1 and 12.')
    if not lite and (
            not 0<=cfg['head_only_epochs']<cfg['epochs'] or not 1<=cfg['unfreeze_last_blocks']<=12):
        parser.error('Expected head_only_epochs < epochs, and unfreeze_last_blocks in 1..12')
    run_finetune(args,cfg)


if __name__=='__main__':main()
