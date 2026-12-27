"""Train the existing CVSR objective with STAN-FC rescoring of candidate subsets."""

from collections import Counter
from itertools import groupby
import time

import torch
from torch.nn import functional as F

from ag_star.models.heads import globals_of, initialized_head
from ag_star.runtime import json_save, model_state_hash, torch_read, torch_save
from ag_star.training.head import LEARNING_RATE, WEIGHT_DECAY, order_for
from ag_star.training.schedule import evaluation_epochs
from ag_star.training.staged_training import correction_terms
from association.matrix import affinity


@torch.no_grad()
def rescored_fc(stan, query, candidates):
    """Run the same normalization and frozen FC as historical candidate intervention."""
    _, _, matrix = affinity(torch.cat((query, candidates)), [len(query), len(candidates)])
    raw = stan(matrix.unsqueeze(0))[0]
    n = len(query)
    return (raw[:n, n:] + raw[n:, :n].T) / 2


def intervention(head, stan, prepared, pos, neg, reference, index, zero):
    left, right = prepared
    if index % 2:
        left, right, pos, neg, reference = right, left, pos.T, neg.T, reference.T
    eligible = torch.where((pos > 0).any(1) & (neg > 0).any(1))[0]
    if not len(eligible):
        return zero

    query = eligible[(index // 2) % len(eligible)].view(1)
    row = query[0]
    good = pos[row].argmax().view(1)
    rivals = torch.where(neg[row] > 0)[0]
    order = rivals[reference[row, rivals].argsort(descending=True)]
    hard = order[:1]
    source = left.subset(query)
    query_cls = globals_of(source.fixed)

    def logits(columns):
        target = right.subset(columns)
        base = rescored_fc(stan, query_cls, globals_of(target.fixed))
        return head(base, source, target)[1][0]

    loss = F.softplus(logits(order[:3]).amax() + .7) + F.softplus(logits(hard).amax() + .7)
    loss = loss + F.softplus(-logits(good)[0])
    if len(order) > 1:
        expanded = logits(torch.cat((good, order[-1:], hard)))
        loss = loss + F.softplus(.7 + expanded[2] - expanded[0])
    return .5 * pos[row, good[0]] * loss


def run_epoch(head, stan, optimizer, paths, labels, references, device, seed, epoch, epochs):
    head.train()
    start = time.perf_counter()
    totals = Counter()
    blocks = steps = 0
    for window, path in enumerate(order_for(paths, seed, epoch), 1):
        items = zip(torch_read(path), torch_read(labels[path])["corrections"],
                    torch_read(references[path])["scores"], strict=True)
        for _, records in groupby(items, key=lambda row: row[0][-2]):
            group = [row for row in records if row[2] is not None]
            if not group:
                continue
            optimizer.zero_grad(set_to_none=True)
            for index, (record, target, reference) in enumerate(group):
                base, left, right = record[:3]
                prepared = head.prepare(left), head.prepare(right)
                logits = head(base.to(device), *prepared)[1]
                pos, neg, reference = (value.to(device) for value in (*target[:2], reference))
                sample = steps + epoch + index + 1
                terms = correction_terms(logits, pos, neg, reference, sample)
                changed = intervention(head, stan, prepared, pos, neg, reference, sample, logits.sum() * 0)
                loss = (terms["cvsr_match"] + .45 * terms["cvsr_rank"] + .2 * terms["cvsr_preserve"]
                        + .4 * terms["cvsr_absent"] + .45 * changed)
                terms.update(loss=loss, cvsr_loss=loss, cvsr_intervention=changed)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"CVSR epoch {epoch}, training cache {path}")
                (loss / len(group)).backward()
                totals.update({key: float(value.detach()) for key, value in terms.items()})
                blocks += 1
            gradient = torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            totals["gradient_norm"] += float(gradient)
            optimizer.step()
            steps += 1
        if window % 100 == 0 or window == len(paths):
            print(f"CVSR epoch {epoch}/{epochs}: {window}/{len(paths)} windows", flush=True)
    if not steps:
        raise RuntimeError(f"No usable CVSR supervision in epoch {epoch}")
    stats = {key: value / (steps if key == "gradient_norm" else blocks) for key, value in totals.items()}
    return dict(stats, windows=len(paths), optimizer_steps=steps, candidate_blocks=blocks,
                wall_seconds=time.perf_counter() - start)


def train(stan, paths, labels, references, out, device, seed, initial, report, *, epochs):
    if stan.training or any(p.requires_grad for p in stan.parameters()):
        raise ValueError("CVSR requires a frozen STAN-FC in evaluation mode")
    head = initialized_head("CVSR", seed).to(device)
    head.load_state_dict(initial["model"], strict=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    identity = dict(phase="cvsr", version="CVSR", intervention_fc="recompute_candidate_subset",
                    initial_stan_sha256=model_state_hash(stan.state_dict()),
                    initialization_sha256=model_state_hash(head.state_dict()))
    checkpoints = evaluation_epochs(epochs)
    for epoch in range(1, epochs + 1):
        checkpoint = out / "checkpoints" / f"epoch_{epoch:02}.pt"
        marker = out / "test/CVSR" / f"epoch_{epoch:02}" / "metrics.json"
        signature = dict(identity, epoch=epoch)
        if checkpoint.is_file():
            value = torch_read(checkpoint)
            if any(value.get(key) != expected for key, expected in signature.items()):
                raise ValueError(f"Checkpoint belongs to another experiment: {checkpoint}")
            head.load_state_dict(value["model"], strict=True)
            optimizer.load_state_dict(value["optimizer"])
            print(f"Reusing recomputed CVSR epoch {epoch}", flush=True)
        else:
            if marker.is_file():
                raise ValueError(f"Test result has no corresponding checkpoint: {marker}")
            stats = run_epoch(head, stan, optimizer, paths, labels, references, device, seed, epoch, epochs)
            if model_state_hash(stan.state_dict()) != identity["initial_stan_sha256"]:
                raise RuntimeError("Frozen STAN-FC changed during correction training")
            value = dict(signature, model=head.state_dict(), optimizer=optimizer.state_dict(), training=stats)
            torch_save(checkpoint, value)
        json_save(out / "training" / f"epoch_{epoch:02}.json", value["training"])
        if epoch in checkpoints:
            report(epoch, head.eval(), checkpoint)
