"""Train the CVSR head first on the scoring objective, then on CVSR alone."""

from collections import Counter
from itertools import groupby
import time

import torch
from torch.nn import functional as F

from ag_star.models.cvsr import rankings
from ag_star.models.heads import initialized_head
from ag_star.runtime import json_save, model_state_hash, read, torch_read, torch_save
from ag_star.training.head import LEARNING_RATE, WEIGHT_DECAY, order_for, training_terms
from ag_star.training.schedule import evaluation_epochs


def score_record(head, record, device):
    base, left, right = record[:3]
    _, logits, _, _ = head(base.to(device), head.prepare(left), head.prepare(right))
    return logits


def intervention(logits, pos, neg, reference, index, zero):
    eligible = torch.where((pos > 0).any(1) & (neg > 0).any(1))[0]
    if not len(eligible):
        return zero
    row = eligible[index % len(eligible)]
    positives = pos[row]
    good = positives.argmax()
    rivals = torch.where(neg[row] > 0)[0]
    order = rivals[reference[row, rivals].argsort(descending=True)]
    # CVSR scores each pair independently given its original FC score. Taking
    # entries from the full logits is equivalent to rescoring these subsets.
    scores = logits[row]
    hard = scores[order[0]]
    loss = F.softplus(scores[order[:3]].max() + .7) + F.softplus(hard + .7) + F.softplus(-scores[good])
    if len(order) > 1:
        loss = loss + F.softplus(.7 + hard - scores[good])
    return .5 * positives[good] * loss


def correction_terms(logits, pos, neg, reference, index):
    pos, neg, reference = (value.to(logits.device) for value in (pos, neg, reference))
    zero = logits.sum() * 0
    match, rank, preserve, absent = zero, zero, zero, zero
    for confidence, sign in ((pos, 1), (neg, -1)):
        mask = confidence > 0
        if mask.any():
            weight = confidence[mask]
            bce = F.binary_cross_entropy_with_logits(logits[mask], .5 + sign * .48 * weight, reduction="none")
            match = match + .5 * (bce * weight).mean()
    for student, teacher, positive, negative in (
        (logits, reference, pos, neg), (logits.T, reference.T, pos.T, neg.T)
    ):
        rows, good, rival = rankings(teacher, positive, negative)
        if len(rows):
            weight = positive[rows, good]
            wrong = teacher[rows, good] <= teacher[rows, rival]
            margin = student[rows, good] - student[rows, rival]
            rank = rank + .5 * (F.softplus(.7 - margin) * weight * (1 + 2 * wrong)).mean()
            keep = ~wrong & (weight >= .65)
            if keep.any():
                original = torch.logit(teacher[rows[keep], good[keep]].clamp(1e-5, 1 - 1e-5))
                preserve = preserve + .5 * F.relu(original - student[rows[keep], good[keep]] - .4).mean()
        missing = (~(positive > 0).any(1)) & (negative > 0).all(1)
        if missing.any():
            absent = absent + .5 * F.softplus(student[missing].amax(1) + .7).mean()
    if index % 2:
        logits, pos, neg, reference = logits.T, pos.T, neg.T, reference.T
    changed = intervention(logits, pos, neg, reference, index // 2, zero)
    loss = match + .45 * rank + .2 * preserve + .4 * absent + .45 * changed
    return dict(loss=loss, cvsr_loss=loss, cvsr_match=match, cvsr_rank=rank, cvsr_preserve=preserve,
                cvsr_absent=absent, cvsr_intervention=changed)


@torch.inference_mode()
def cache_reference(teacher, paths, labels, directory, device):
    """Save the frozen phase-one scores and measure what it ranks incorrectly."""
    destinations = {path: directory / path.name for path in paths}
    summary = directory / "summary.json"
    if summary.is_file() and all(path.is_file() for path in destinations.values()):
        return destinations, read(summary)
    totals = Counter(comparisons=0, fc_wrong_or_tied=0, cvsr_wrong_or_tied=0)
    for step, path in enumerate(paths, 1):
        destination = destinations[path]
        if destination.is_file():
            counts = torch_read(destination)["counts"]
        else:
            scores, counts = [], Counter()
            items = zip(torch_read(path), torch_read(labels[path])["corrections"], strict=True)
            for record, (pos, neg, _) in items:
                base, left, right = record[:3]
                score = None
                if (pos > 0).any() or (neg > 0).any():
                    score = teacher(base.to(device), teacher.prepare(left), teacher.prepare(right))[0].cpu()
                    for prior, original, positive, negative in (
                        (score, base, pos, neg), (score.T, base.T, pos.T, neg.T)
                    ):
                        rows, good, hard = rankings(prior, positive, negative)
                        counts["comparisons"] += len(rows)
                        counts["cvsr_wrong_or_tied"] += int((prior[rows, good] <= prior[rows, hard]).sum())
                        _, _, fc_hard = rankings(original, positive, negative)
                        counts["fc_wrong_or_tied"] += int((original[rows, good] <= original[rows, fc_hard]).sum())
                scores.append(score)
            torch_save(destination, dict(scores=scores, counts=dict(counts)))
        totals.update(counts)
        if step % 500 == 0 or step == len(paths):
            print(f"Frozen CVSR reference: {step}/{len(paths)} windows", flush=True)
    json_save(summary, dict(totals))
    return destinations, dict(totals)


def run_training_epoch(phase, head, optimizer, paths, labels, references, device, seed, epoch, epochs):
    head.train()
    start = time.perf_counter()
    totals = Counter()
    blocks = steps = 0
    parameters = list(head.parameters())
    for window, path in enumerate(order_for(paths, seed, epoch), 1):
        records = torch_read(path)
        targets = torch_read(labels[path])
        if phase == "base":
            items = zip(records, targets["identity"], [None] * len(records), strict=True)
        else:
            items = zip(records, targets["corrections"], torch_read(references[path])["scores"], strict=True)
        for _, records_for_pair in groupby(items, key=lambda row: row[0][-2]):
            group = list(records_for_pair)
            if phase == "cvsr":
                group = [row for row in group if row[2] is not None]
            if not group:
                continue
            optimizer.zero_grad(set_to_none=True)
            for index, (record, target, reference) in enumerate(group):
                if phase == "base":
                    terms, _ = training_terms(head, record, None, device, identity_labels=target)
                else:
                    logits = score_record(head, record, device)
                    terms = correction_terms(logits, target[0], target[1], reference, steps + epoch + index + 1)
                loss = terms["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{phase} epoch {epoch}: nonfinite loss at {path}")
                (loss / len(group)).backward()
                totals.update({key: float(value.detach()) for key, value in terms.items()})
                blocks += 1
            totals["gradient_norm"] += float(torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True))
            optimizer.step()
            steps += 1
        if window % 100 == 0 or window == len(paths):
            average = totals["loss"] / blocks if blocks else float("nan")
            print(f"{phase} epoch {epoch}/{epochs}: window {window}/{len(paths)}, loss={average:.6f}", flush=True)
    if not steps:
        raise RuntimeError(f"No training signal for {phase} epoch {epoch}")
    stats = {key: value / (steps if key == "gradient_norm" else blocks) for key, value in totals.items()}
    stats.update(windows=len(paths), optimizer_steps=steps, candidate_blocks=blocks,
                 wall_seconds=time.perf_counter() - start)
    return stats


def train_phase(phase, stan, paths, labels, references, directory, device, seed, on_epoch, *, epochs, initial=None):
    head = initialized_head("CVSR", seed).to(device)
    if initial is not None:
        head.load_state_dict(initial["model"], strict=True)
    identity = dict(phase=phase, version="CVSR", frozen_stan=True,
                    initial_stan_sha256=model_state_hash(stan.state_dict()),
                    initialization_sha256=model_state_hash(head.state_dict()))
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    checkpoints = evaluation_epochs(epochs)
    for epoch in range(1, epochs + 1):
        destination = directory / "checkpoints" / f"epoch_{epoch:02}.pt"
        journal = directory / "training" / f"epoch_{epoch:02}.json"
        metrics = directory / "test/CVSR" / f"epoch_{epoch:02}" / "metrics.json"
        signature = dict(identity, epoch=epoch)
        if destination.is_file():
            value = torch_read(destination)
            if any(value[key] != expected for key, expected in signature.items()):
                raise ValueError(f"Checkpoint belongs to a different experiment: {destination}")
            head.load_state_dict(value["model"], strict=True)
            optimizer.load_state_dict(value["optimizer"])
            print(f"Reusing {phase} epoch {epoch}", flush=True)
        else:
            if metrics.is_file():
                raise ValueError(f"Test result has no corresponding checkpoint: {metrics}")
            stats = run_training_epoch(phase, head, optimizer, paths, labels, references, device, seed, epoch, epochs)
            if model_state_hash(stan.state_dict()) != identity["initial_stan_sha256"]:
                raise RuntimeError("Frozen STAN-FC changed during training")
            value = dict(signature, model=head.state_dict(), optimizer=optimizer.state_dict(), training=stats)
            torch_save(destination, value)
        json_save(journal, value["training"])
        if epoch in checkpoints:
            on_epoch(phase, epoch, head.eval(), destination)
    return value
