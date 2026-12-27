"""Candidate supervision for CVSR."""
import torch
from torch.nn import functional as F

from ag_star.models.heads import LOCAL_WIDTH


def local_scores(left_features, right_features):
    a, b = [features[:, -(LOCAL_WIDTH + 2):-2].float().reshape(-1, 5, 120)
            for features in (left_features, right_features)]
    matches = torch.einsum("nkd,mld->nmkl", a, b)
    return (matches.amax(-1).mean(-1) + matches.amax(-2).mean(-1)) / 2


def local_agreement(local):
    return (local >= local.amax(1, keepdim=True) - .15) & (local >= local.amax(0, keepdim=True) - .15)


def pseudo_targets(base, left, right, labels, overlaps, *, local_filter=True):
    # Historical CVSR verifies the CLS proposal with five fixed patch pools.
    rows, cols = labels["left"], labels["right"]
    keep = (local_agreement(local_scores(left[0], right[0]))[rows, cols]
            if local_filter else torch.ones_like(rows, dtype=torch.bool))
    pos, neg = torch.zeros_like(base), torch.zeros_like(base)
    for i, j, weight in zip(rows[keep], cols[keep], labels["confidence"][keep].clamp(.15, .9)):
        pos[i, j] = weight
        neg[i] = torch.maximum(neg[i], (overlaps[1][j] <= .15) * weight)
        neg[:, j] = torch.maximum(neg[:, j], (overlaps[0][i] <= .15) * weight)
    neg[pos > 0] = 0
    return pos, neg


def rankings(score, pos, neg):
    rows = torch.where((pos > 0).any(1) & (neg > 0).any(1))[0]
    match = pos[rows].argmax(1)
    rival = score[rows].masked_fill(neg[rows] <= 0, -torch.inf).argmax(1)
    return rows, match, rival


def intervention(head, left, right, pos, neg, prior, index, zero):
    eligible = torch.where((pos > 0).any(1) & (neg > 0).any(1))[0]
    if not len(eligible):
        return zero
    query = eligible[index % len(eligible)].view(1)
    row = int(query[0])
    good = pos[row].argmax().view(1)
    rivals = torch.where(neg[row] > 0)[0]
    order = rivals[prior[row, rivals].argsort(descending=True)]
    hard = order[:1]
    source = left.subset(query)

    def logits(columns):
        target = right.subset(columns)
        # Removing candidates must preserve each edge's full-candidate FC evidence.
        base = prior[query[:, None], columns[None, :]]
        _, score, *_ = head(base, source, target)
        return score[0]

    weight = pos[row, good[0]]
    loss = .5 * weight * (F.softplus(logits(order[:3]).max() + .7)
                          + F.softplus(logits(hard).max() + .7)
                          + F.softplus(-logits(good)[0]))
    if len(order) > 1:
        expanded = logits(torch.cat((good, order[-1:], hard)))
        pair = logits(torch.cat((good, hard)))
        loss = loss + .5 * weight * F.softplus(.7 + expanded[2] - expanded[0])
        loss = loss + .05 * F.smooth_l1_loss(pair[0], expanded[0].detach())
    return loss


def correction_terms(head, logits, prepared, cached, index):
    pos, neg, prior = (value.to(logits.device) for value in cached)
    zero = logits.sum() * 0
    match, rank, preserve, absent = zero, zero, zero, zero
    for confidence, sign in ((pos, 1), (neg, -1)):
        mask = confidence > 0
        if mask.any():
            weight = confidence[mask]
            bce = F.binary_cross_entropy_with_logits(logits[mask], .5 + sign * .48 * weight, reduction="none")
            match = match + .5 * (bce * weight).mean()
    for student, teacher, p, n in ((logits, prior, pos, neg), (logits.T, prior.T, pos.T, neg.T)):
        rows, good, rival = rankings(teacher, p, n)
        if len(rows):
            confidence = p[rows, good]
            wrong = teacher[rows, good] <= teacher[rows, rival]
            margin = student[rows, good] - student[rows, rival]
            rank = rank + .5 * (F.softplus(.7 - margin) * confidence * (1 + 2 * wrong)).mean()
            keep = ~wrong & (confidence >= .65)
            if keep.any():
                old_logit = torch.logit(teacher[rows[keep], good[keep]].clamp(1e-5, 1 - 1e-5))
                preserve = preserve + .5 * F.relu(old_logit - student[rows[keep], good[keep]] - .4).mean()
        missing = (~(p > 0).any(1)) & (n > 0).all(1)
        if missing.any():
            absent = absent + .5 * F.softplus(student[missing].amax(1) + .7).mean()
    left, right = prepared
    if index % 2:
        left, right, pos, neg, prior = right, left, pos.T, neg.T, prior.T
    changed = intervention(head, left, right, pos, neg, prior, index // 2, zero)
    loss = match + .45 * rank + .2 * preserve + .4 * absent + .45 * changed
    return dict(cvsr_loss=loss, cvsr_match=match, cvsr_rank=rank, cvsr_preserve=preserve,
                cvsr_absent=absent, cvsr_intervention=changed)
