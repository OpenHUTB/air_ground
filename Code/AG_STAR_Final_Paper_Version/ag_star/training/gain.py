"""Frozen, paired counterfactual labels on legal full-coverage cuts."""
from collections import Counter

import torch
from torch.nn import functional as F

from ag_star.models.regions import LEAVES, MAX_REGIONS, ROOT, RULE_THRESHOLD, cut


def counterfactuals(children):
    """Return all reachable nodes with a legal merge/split pair."""
    frontier = [(ROOT, [])]
    while frontier:
        node, siblings = frontier.pop()
        if node < LEAVES or len(siblings) >= MAX_REGIONS - 1:
            continue
        a, b = map(int, children[node])
        if siblings:
            yield node, [*siblings, node], [*siblings, a, b]
        frontier.extend(((a, [*siblings, b]), (b, [*siblings, a])))


def local_similarity(sim, a_size, b_size):
    row, col = sim.amax(-1), sim.amax(-2)
    original = (row.mean(-1) + col.mean(-1)) / 2
    area = ((row * a_size / a_size.sum(-1, keepdim=True)).sum(-1)
            + (col * b_size / b_size.sum(-1, keepdim=True)).sum(-1)) / 2
    return original, area


def label_direction(merge, split, area_merge, area_split, confidence, duplicate,
                    *, tolerance=0.04, cutoff=0.03, temperature=0.10):
    gain = (merge[0] - merge[1:].max()) - (split[0] - split[1:].max())
    area_gain = (area_merge[0] - area_merge[1:].max()) - (area_split[0] - area_split[1:].max())
    fixed = int((merge[1:] + split[1:]).argmax()) + 1
    fixed_gain = (merge[0] - merge[fixed]) - (split[0] - split[fixed])
    positive_gain = merge[0] - split[0]
    eligible = (gain.abs() > cutoff and confidence >= .5 and
                gain * area_gain > 0 and gain * fixed_gain > 0 and
                gain.sign() * positive_gain >= -tolerance and duplicate < .995)
    weight = confidence * gain.abs().clamp(max=.2) / .2 if eligible else gain.new_zeros(())
    return dict(delta=float(gain), area_delta=float(area_gain), fixed_rival_delta=float(fixed_gain),
                positive_delta=float(positive_gain), duplicate_similarity=float(duplicate),
                target=float((gain / temperature).sigmoid()), weight=float(weight))


def eligible_negatives(positive, candidates, score):
    order = sorted(set(candidates) - {positive}, key=lambda j: (-float(score[j]), j))
    return order[:3]


@torch.no_grad()
def build_labels(left, right, targets, same_view_iou, current, temporal_valid):
    """Use only frozen appearance, original verified positives, and plausible rivals."""
    positive_rows = targets["left"].tolist()
    positive_cols = targets["right"].tolist()
    confidences = targets["confidence"].tolist()
    result, audit = [], Counter()
    for direction, (source, target, rows, cols, iou, similarity, linked) in enumerate((
        (left, right, positive_rows, positive_cols, same_view_iou[1], current, temporal_valid[1]),
        (right, left, positive_cols, positive_rows, same_view_iou[0], current.T, temporal_valid[0]),
    )):
        source_children, source_sizes, depths, source_meta, source_features = source
        target_children, target_sizes, _, target_meta, target_features = target
        source_features, target_features = source_features.float(), target_features.float()
        other_cuts = [cut(tree.numpy(), meta[:, 0].numpy(), threshold=RULE_THRESHOLD)
                      for tree, meta in zip(target_children, target_meta)]
        labels = []
        for row, col, confidence in zip(rows, cols, confidences):
            if confidence < .5:
                audit["weak_positives"] += 1
                continue
            plausible = torch.where((iou[col] <= .15) & linked)[0].tolist()
            negatives = eligible_negatives(col, plausible, similarity[row])
            if not negatives:
                audit["missing_rivals"] += 1
                continue
            ids = [col, *negatives]
            matrix = [source_features[row] @ target_features[j, other_cuts[j]].T for j in ids]
            child = source_children[row]
            for node, merge, split in counterfactuals(child.numpy()):
                scores = [
                    [local_similarity(sim[proposal], source_sizes[row, proposal].float(),
                                      target_sizes[j, other_cuts[j]].float())
                     for sim, j in zip(matrix, ids)]
                    for proposal in (merge, split)
                ]
                m, ma = map(torch.stack, zip(*scores[0]))
                s, sa = map(torch.stack, zip(*scores[1]))
                diagnostic = label_direction(m, s, ma, sa, confidence, source_meta[row, node - LEAVES, 0])
                diagnostic.update(row=row, node=node, positive=col, negatives=negatives,
                                  depth=int(depths[row, node]), area=int(source_sizes[row, node]),
                                  region_count=len(merge), merge=merge, split=split,
                                  other_cuts=[other_cuts[j] for j in ids], direction=direction)
                audit["candidates"] += 1
                audit["near_duplicate"] += diagnostic["duplicate_similarity"] >= .995
                audit["accepted"] += diagnostic["weight"] > 0
                audit["prefer_merge"] += diagnostic["weight"] > 0 and diagnostic["delta"] > 0
                audit["prefer_split"] += diagnostic["weight"] > 0 and diagnostic["delta"] < 0
                labels.append(diagnostic)
        result.append(labels)
    return result, audit


def gain_loss(prepared, labels):
    predictions, targets, weights = [], [], []
    for side, entries in zip(prepared, labels):
        accepted = [item for item in entries if item["weight"] > 0]
        if accepted:
            row, node, target, weight = map(list, zip(*(
                (x["row"], x["node"] - LEAVES, x["target"], x["weight"]) for x in accepted
            )))
            predictions.append(side.logits[row, node])
            targets.extend(target)
            weights.extend(weight)
    if not predictions:
        return prepared[0].logits.sum() * 0
    pred = torch.cat(predictions)
    conf = pred.new_tensor(weights)
    loss = F.binary_cross_entropy_with_logits(pred, pred.new_tensor(targets), reduction="none")
    return (loss * conf).sum() / conf.sum().clamp_min(1e-8)
