"""Pretrain the original Lite STAN-FC with MvMHAT++ synthetic associations."""

import argparse
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))
from common import LITE, save_json, save_torch, seed_all, sha, source_hashes
from stan_synthetic import generate_gt_label, generate_noise_matrix
from training_engine import (
    append_history, check_resume_before_writing, device_for, output_directory, restore, save_epoch,
)

sys.path.insert(0, str(LITE))
import config as C
from losses.official import nuclear_norm, one_pred_row_col_loss, symmetry_loss, weighted_binary_focal_entropy
from models.stan_fc import STAN_FC

STAGE = 'stan_fc_pretraining'


def synthetic_data(count, seed):
    # The original generator uses Python's global random state. Keep this
    # fixture deterministic without changing the trainer's shuffle sequence.
    previous = random.getstate()
    random.seed(seed)
    try:
        data = []
        for _ in range(count):
            gt, sizes = generate_gt_label(2, 9, 15, .6, 2, 2)
            scores = generate_noise_matrix(gt.copy(), sizes, .9, .05, .3, .2, .1, .75, .65)
            data.append((torch.from_numpy(scores), torch.from_numpy(gt), sizes))
        return data
    finally:
        random.setstate(previous)


def pretraining_loss(model, sample, device):
    affinity, target, sizes = sample
    affinity, target = affinity.to(device), target.to(device)
    prediction = model(affinity[None])[0].clamp(.0001, .9999)
    return (C.cross_entropy * weighted_binary_focal_entropy(prediction, target)
            + C.symmetry_loss * symmetry_loss(prediction)
            + C.nuclear_norm * nuclear_norm(prediction)
            + C.sum_loss * one_pred_row_col_loss(prediction, len(sizes)))


def train(args):
    seed_all(args.seed)
    device = device_for(args)
    model = STAN_FC().to(device)
    if args.check:
        loss = pretraining_loss(model, synthetic_data(1, args.seed)[0], device)
        loss.backward()
        grad_norm = model.fc4.weight.grad.norm()
        if not torch.isfinite(loss) or not torch.isfinite(grad_norm) or grad_norm <= 0:
            raise FloatingPointError('Invalid STAN-FC pretraining gradient.')
        print(f'STAN-FC pretraining check passed on {device} (loss {loss.item():.6f}).', flush=True)
        return

    cfg = {'epochs': args.epochs, 'samples': args.samples, 'seed': args.seed,
           'learning_rate': C.LEARNING_RATE, 'save_every': args.epochs}
    signature = {'stage': STAGE, 'config': cfg, 'device_type': device.type,
                 'code_sha256': source_hashes(),
                 'stan_sha256': sha(LITE / 'models/stan_fc.py'),
                 'loss_sha256': {name: sha(LITE / name) for name in ['config.py', 'losses/official.py']}}
    check_resume_before_writing(args.resume, signature)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    start_epoch, updates = restore(args.resume, model, optimizer, scaler, signature)
    out = output_directory('pretrain_stan', args.resume)
    save_json(out / 'configuration.json', signature)
    save_json(out / 'status.json', {'state': 'running', 'completed_epoch': start_epoch})
    print(f'Generating {args.samples} synthetic two-view matrices. Output: {out}', flush=True)
    try:
        data = synthetic_data(args.samples, args.seed)
        for epoch in range(start_epoch + 1, args.epochs + 1):
            start = time.perf_counter()
            total = 0.
            order = list(range(len(data)))
            random.Random(args.seed + epoch).shuffle(order)
            for step, index in enumerate(order, 1):
                optimizer.zero_grad(set_to_none=True)
                loss = pretraining_loss(model, data[index], device)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite STAN-FC pretraining loss.')
                loss.backward()
                optimizer.step()
                updates += 1
                total += loss.item()
                if step % 1000 == 0 or step == len(data):
                    print(f'epoch={epoch}/{args.epochs} sample={step}/{len(data)} loss={total / step:.6f}', flush=True)
            average = total / len(data)
            append_history(out, epoch, average, cfg['learning_rate'], len(data), updates, time.perf_counter() - start)
            save_epoch(out, STAGE, model, optimizer, scaler, signature, epoch, updates, average, cfg)
            save_json(out / 'status.json', {'state': 'running', 'completed_epoch': epoch, 'optimizer_steps': updates})
        exported = out / 'stan_last.pth'
        save_torch(exported, {'stage': STAGE, 'epoch': args.epochs, 'optimizer_steps': updates,
                             'model': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                             'stan_sha256': signature['stan_sha256']})
        save_json(out / 'status.json', {'state': 'complete', 'completed_epoch': args.epochs, 'optimizer_steps': updates})
        save_json(out.parent / 'latest_stan_pretraining.json',
                  {'checkpoint': str(exported), 'epoch': args.epochs, 'sha256': sha(exported)})
    except BaseException:
        save_json(out / 'status.json', {'state': 'interrupted_or_failed'})
        raise
    print(f'STAN-FC pretraining complete: {exported}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--samples', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=C.PRETRAIN_MAX_EPOCH)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.samples < 1 or args.epochs < 1 or (args.check and args.resume):
        parser.error('Expected positive samples and epochs. --check cannot be combined with --resume.')
    train(args)


if __name__ == '__main__':
    main()
