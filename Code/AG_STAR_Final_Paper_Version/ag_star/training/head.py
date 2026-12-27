"""Optimize the CVSR head on all eligible training camera pairs."""
from collections import Counter
import random
import time
from itertools import groupby

import torch
from torch.nn import functional as F

from ag_star.training.gain import gain_loss
from ag_star.models.heads import initialized_head
from ag_star.runtime import model_state_hash, torch_read, torch_save
from ag_star.models.cvsr import correction_terms
from train_cseac_v2 import _comparison_terms

LEARNING_RATE = 8e-4
WEIGHT_DECAY = .01
GAIN_WEIGHT = .5


def training_terms(head, record, gain, device, *, cvsr=None, identity_labels=None):
    frozen_base, left, right, changed_left, changed_right, labels, *_ = record
    labels = {key: value.to(device) for key, value in (labels if identity_labels is None else identity_labels).items()}
    left_idx, right_idx = labels["left"], labels["right"]
    row, col = labels["row_valid"], labels["col_valid"]
    indices = torch.stack((
        torch.cat((left_idx, left_idx[row], labels["col_other"][col])),
        torch.cat((right_idx, labels["row_other"][row], right_idx[col])),
    )).unique(dim=1)
    prepared = [head.prepare(side, soft=head.selector is not None) for side in (left, right)]
    base = frozen_base.to(device)
    _, logits, correction, _ = head(base, *prepared, supervised=indices)
    perturbed = [head.prepare(side) for side in (changed_left, changed_right)]
    _, _, changed, _ = head(base, *perturbed)
    classification, ranking, accuracy = _comparison_terms(logits, labels)
    consistency = F.smooth_l1_loss(changed, correction.detach(), beta=.5)
    penalty = correction.square().mean()
    common = classification + .5 * ranking + .1 * consistency + .025 * penalty
    extra = gain_loss(prepared, gain) if gain is not None else common.new_zeros(())
    expected = torch.cat([side.mass.sum(-1) for side in prepared]).mean() if head.selector else common.new_zeros(())
    terms = dict(loss=common + GAIN_WEIGHT * extra, classification=classification, ranking=ranking,
                 intervention_consistency=consistency, correction_penalty=penalty, rival_accuracy=accuracy,
                 gain=extra, proxy_expected_regions=expected)
    if cvsr is not None:
        (positives, negatives, _), index = cvsr
        terms.update(correction_terms(head, logits, prepared, (positives, negatives, frozen_base), index))
        terms["loss"] = terms["loss"] + terms["cvsr_loss"]
    return terms, prepared


def order_for(paths, seed, epoch):
    order = list(paths)
    random.Random(seed + epoch).shuffle(order)
    return order


@torch.inference_mode()
def cut_change(head, paths, seed, device, initial_model=None):
    baseline = initialized_head(head.version, seed).to(device).eval()
    if initial_model is not None:
        baseline.load_state_dict(initial_model, strict=True)
    stride = max(1, (len(paths) + 23) // 24)
    changed, seen = 0, 0
    for path in paths[::stride]:
        for _, left, right, *_ in torch_read(path):
            for crop in (left, right):
                original = baseline.prepare(crop).cuts
                learned = head.prepare(crop).cuts
                changed += sum(a != b for a, b in zip(original, learned))
                seen += len(original)
    return {"changed": changed, "crops": seen, "fraction": changed / seen}


def train_epoch(version, stan, paths, gain_paths, supervision, directory, previous, epoch, seed, device, *,
                epochs):
    destination = directory / f"epoch_{epoch:02}.pt"
    head = initialized_head(version, seed)
    initial = model_state_hash(head.state_dict())
    initial_stan_hash = model_state_hash(stan.state_dict())
    if destination.is_file():
        value = torch_read(destination)
        if (value["version"], value["epoch"], value["initialization_sha256"], value["initial_stan_sha256"]) != (
                version, epoch, initial, initial_stan_hash):
            raise ValueError(f"Unrelated checkpoint at {destination}")
        if "stan" in value or not value.get("frozen_stan"):
            raise ValueError(f"Expected a head-only checkpoint at {destination}")
        print(f"Reusing trained {version} epoch {epoch}", flush=True)
        return value
    initial_selector = dict(head.selector.state_dict()) if head.selector is not None else {}
    initial_selector = {k: value.clone() for k, value in initial_selector.items()}
    head.to(device)
    stan.eval().requires_grad_(False)
    parameters = list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    if previous is not None:
        if (previous["version"], previous["epoch"], previous["initialization_sha256"], previous["initial_stan_sha256"]) != (
                version, epoch - 1, initial, initial_stan_hash):
            raise ValueError(f"Cannot resume {version} from an unrelated epoch")
        head.load_state_dict(previous["model"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    total, distribution, probabilities = Counter(), Counter(), torch.zeros(10, dtype=torch.long)
    blocks = positive_gain = optimizer_steps = 0
    uses_cvsr = version in ("CVSR", "Adaptive-Gain-Center")
    order = order_for(paths, seed, epoch)
    for step, path in enumerate(order, 1):
        batch = torch_read(path)
        gains = torch_read(gain_paths[path])["accepted"] if version in ("Adaptive-Gain", "Adaptive-Gain-Center") else [None] * len(batch)
        assert len(gains) == len(batch)
        labels = torch_read(supervision[path])
        identities = labels["identity"]
        corrections = labels["corrections"] if uses_cvsr else [None] * len(batch)
        if len(corrections) != len(batch) or len(identities) != len(batch):
            raise ValueError(f"Cached supervision does not match the training windows: {path}")
        for _, pair_records in groupby(zip(batch, gains, corrections, identities), key=lambda row: row[0][-2]):
            pair_records = list(pair_records)
            optimizer.zero_grad(set_to_none=True)
            for block, (record, gain, correction, labels) in enumerate(pair_records):
                cue = (correction, optimizer_steps + epoch + block + 1) if uses_cvsr else None
                pieces, prepared = training_terms(head, record, gain, device, cvsr=cue, identity_labels=labels)
                if not torch.isfinite(pieces["loss"]):
                    raise FloatingPointError(f"Nonfinite {version} loss at {path}")
                (pieces["loss"] / len(pair_records)).backward()
                total.update({k: float(v.detach()) for k, v in pieces.items()})
                for side in prepared:
                    distribution.update(map(len, side.cuts))
                    if side.logits is not None:
                        p = (side.logits.detach().sigmoid().flatten().cpu() * 10).long().clamp(0, 9)
                        probabilities += torch.bincount(p, minlength=10)
                positive_gain += sum(map(len, gain)) if gain is not None else 0
                blocks += 1
            if head.selector is not None:
                gradients = [p.grad.norm() for p in head.selector.parameters() if p.grad is not None]
                selector_norm = float(torch.stack(gradients).norm()) if gradients else 0.
                total["selector_grad_norm"] += selector_norm
                total["selector_nonzero_steps"] += int(selector_norm > 0)
            total["gradient_norm"] += float(torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True))
            optimizer.step()
            optimizer_steps += 1
        if step % 100 == 0 or step == len(order):
            print(f"{version} epoch {epoch}/{epochs} window {step}/{len(order)} "
                  f"loss={total['loss'] / blocks:.6f}", flush=True)
    stats = {k: v / blocks for k, v in total.items() if k not in (
        "gradient_norm", "stan_grad_norm", "selector_grad_norm", "selector_nonzero_steps")}
    if model_state_hash(stan.state_dict()) != initial_stan_hash or any(p.grad is not None for p in stan.parameters()):
        raise RuntimeError("Frozen STAN-FC was modified during CVSR training")
    stats.update(windows=len(order), optimizer_steps=optimizer_steps, candidate_blocks=blocks, gain_labels=positive_gain,
                 wall_seconds=time.perf_counter() - start,
                 peak_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
                 gradient_norm=total["gradient_norm"] / optimizer_steps,
                 stan_grad_norm=0.0, stan_parameter_change=0.0, stan_sha256=initial_stan_hash,
                 selector_grad_norm=total["selector_grad_norm"] / optimizer_steps,
                 selector_nonzero_steps=total["selector_nonzero_steps"],
                 region_counts=dict(distribution), merge_probability_histogram=probabilities.tolist(),
                 selector_parameter_change=(float(torch.stack([
                     (v.detach().cpu() - initial_selector[k]).norm()
                     for k, v in head.selector.state_dict().items()
                 ]).norm()) if head.selector else 0.))

    if head.selector is not None:
        stats["cut_change_from_initialization"] = cut_change(head.eval(), paths, seed, device)
    value = dict(version=version, epoch=epoch, initialization_sha256=initial, model=head.state_dict(),
                 frozen_stan=True, initial_stan_sha256=initial_stan_hash,
                 optimizer=optimizer.state_dict(), training=stats)
    torch_save(destination, value)
    return value


def head_at(version, value, seed, device):
    head = initialized_head(version, seed)
    head.load_state_dict(value["model"], strict=True)
    return head.to(device).eval()
