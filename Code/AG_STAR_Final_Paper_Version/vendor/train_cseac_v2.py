"""Fit a frame-level FC calibration head from frozen, temporally validated targets."""
import csv
import json
import random
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from lite_evaluation.run import TestGroup
from association.matrix import affinity
from cseac_v2 import CalibratorV2, extract, intervene
from cseac_tracking import temporal_links


MIN_PROPOSAL_MARGIN = .015
MAX_CONFIRMATION_DISAGREEMENT = .04
MAX_RIVAL_BOX_IOU = .15


def _axis_margin(values):
    """Subtract the best alternative in each row, leaving singleton rows neutral."""
    if values.shape[1] == 1:
        return torch.full_like(values, torch.inf)
    nearest = values.topk(2, dim=1)
    columns = torch.arange(values.shape[1], device=values.device)
    other = torch.where(columns == nearest.indices[:, :1], nearest.values[:, 1:], nearest.values[:, :1])
    return values - other


def _box_iou(boxes):
    a, b = boxes[:, None], boxes[None, :]
    left = torch.maximum(a[..., :2], b[..., :2])
    right = torch.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    intersection = (right - left).clamp_min(0).prod(-1)
    area = boxes[:, 2:].prod(-1)
    return intersection / (area[:, None] + area[None, :] - intersection).clamp_min(1e-8)


def score_targets(current, adjacent, current_boxes, adjacent_boxes):
    """Propose in one frame, transfer through two box links, and verify in the other.

    Cosine keeps candidate evidence before count-dependent softmax. Negatives are
    limited to plausible alternatives known to be different from the anchor's
    partner by coexistence in its camera, with overlapping boxes excluded.
    """
    left_index, left_link = temporal_links(current_boxes[0], adjacent_boxes[0])
    right_index, right_link = temporal_links(current_boxes[1], adjacent_boxes[1])
    both_link = left_link[:, None] & right_link[None, :]
    proposal_margin = torch.minimum(_axis_margin(adjacent), _axis_margin(adjacent.T).T)
    proposals = (proposal_margin >= MIN_PROPOSAL_MARGIN) & (adjacent > 0.)
    if adjacent.numel() == 1:
        proposals.zero_()
    proposed_here = proposals[left_index[:, None], right_index[None, :]]
    linked_proposals = both_link & proposed_here
    support_margin = torch.minimum(_axis_margin(current), _axis_margin(current.T).T)
    confirmed = linked_proposals & (support_margin >= -MAX_CONFIRMATION_DISAGREEMENT) & (current > 0.)
    left, right = torch.where(confirmed)
    if len(left) == 0:
        return None, len(left), int(linked_proposals.sum())

    row_rivals = _box_iou(current_boxes[1])[right] <= MAX_RIVAL_BOX_IOU
    col_rivals = (_box_iou(current_boxes[0])[left] <= MAX_RIVAL_BOX_IOU).T
    row_rivals &= right_link[None, :]
    col_rivals &= left_link[:, None]
    # Use the best plausible rival under the frozen appearance teacher.
    row_other = current[left].masked_fill(~row_rivals, -torch.inf).argmax(1)
    col_other = current[:, right].masked_fill(~col_rivals, -torch.inf).argmax(0)
    row_valid = row_rivals.any(1)
    col_valid = col_rivals.any(0)
    valid = row_valid | col_valid

    confidence = proposal_margin[left_index[left], right_index[right]]
    confidence = .3 + .7 * ((confidence - MIN_PROPOSAL_MARGIN) / .065).clamp(0., 1.)
    confidence *= .5 + .5 * ((support_margin[left, right] + .04) / .08).clamp(0., 1.)
    targets = dict(left=left[valid], right=right[valid], row_other=row_other[valid],
                   col_other=col_other[valid], row_valid=row_valid[valid],
                   col_valid=col_valid[valid], confidence=confidence[valid])
    return (targets if valid.any() else None), len(left), int(linked_proposals.sum())


def _features(model, rgb, heights, mean, std):
    pieces = [extract(model.backbone.vit, images, sizes, mean, std)
              for images, sizes in zip(rgb.split(32), heights.split(32))]
    cls, evidence = zip(*pieces)
    return torch.cat(cls), torch.cat(evidence)


@torch.no_grad()
def cache_windows(model, manifest, cfg, device, folder, max_windows=None, audit_path=None):
    if max_windows is not None and max_windows < 1:
        raise ValueError("The window limit must be positive.")
    mean = torch.tensor(cfg['mean'], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg['std'], device=device).view(1, 3, 1, 1)
    folder.mkdir()
    groups = {}
    paths = []
    attempted = 0
    for group in manifest['groups']:
        if group['name'] not in manifest['train']:
            continue
        counts = Counter()
        dataset = TestGroup(group)
        for index in range(0, len(dataset) - 1, 2):
            if max_windows is not None and attempted >= max_windows:
                break
            attempted += 1
            counts['attempted_windows'] += 1
            observations = [item for f in (index, index + 1) for item in dataset[f][1]]
            sizes = [len(item[1]) for item in observations]
            if not all(sizes):
                continue
            counts['nonempty_windows'] += 1
            rgb = torch.as_tensor(np.concatenate([item[2] for item in observations]), device=device).float() / 255
            boxes = [rgb.new_tensor(item[1]) for item in observations]
            heights = torch.cat([xywh[:, 3] for xywh in boxes])
            cls, evidence = _features(model, rgb, heights, mean, std)
            cosine, _, affinities = affinity(cls, sizes)
            spans = np.cumsum([0, *sizes])
            sections = [slice(a, b) for a, b in zip(spans, spans[1:])]
            source = [(i, i + 1) for i in (0, 2)]
            targets = []
            for (i, j), (k, l) in (source, source[::-1]):
                labels, verified, transferred = score_targets(
                    cosine[sections[i], sections[j]], cosine[sections[k], sections[l]],
                    (boxes[i], boxes[j]), (boxes[k], boxes[l]))
                counts['linked_proposals'] += transferred
                counts['verified_positives'] += verified
                if labels is not None:
                    targets.append((i, j, labels))
                    counts['ranking_blocks'] += 1
                    counts['ranking_positives'] += len(labels['left'])
                    counts['ranking_negatives'] += int(labels['row_valid'].sum() + labels['col_valid'].sum())
            if targets:
                counts['ranking_windows'] += 1
                raw = model.stan(affinities[None])[0]
                base = (raw + raw.T) / 2
                _, changed = _features(model, intervene(rgb), heights, mean, std)
                record = [(base[sections[i], sections[j]].cpu(),
                           evidence[sections[i]].cpu(), evidence[sections[j]].cpu(),
                           changed[sections[i]].cpu(), changed[sections[j]].cpu(),
                           {key: value.cpu() for key, value in labels.items()}) for i, j, labels in targets]
                path = folder / f'{len(paths):06d}.pt'
                torch.save(record, path)
                paths.append(path)
            if counts['attempted_windows'] % 50 == 0:
                print('CSEAC v2 cache', group['name'], index + 2, '/', len(dataset),
                      'training windows with comparisons:', len(paths), flush=True)
        groups[group['name']] = dict(counts)
        if max_windows is not None and attempted >= max_windows:
            break
    totals = sum((Counter(values) for values in groups.values()), Counter())
    coverage = dict(teacher='adjacent_frozen_cls_and_reciprocal_box_iou',
                    proposal_margin=MIN_PROPOSAL_MARGIN,
                    maximum_confirmation_disagreement=MAX_CONFIRMATION_DISAGREEMENT,
                    maximum_rival_box_iou=MAX_RIVAL_BOX_IOU,
                    totals=dict(totals), groups=groups)
    audit_path = audit_path or (folder / 'coverage.json')
    audit_path.write_text(json.dumps(coverage, indent=2) + '\n', encoding='utf8')
    print('CSEAC v2 coverage:', dict(totals), flush=True)
    if not paths:
        raise ValueError('No supported cross-view training comparisons in the requested windows.')
    return paths


def _comparison_terms(logits, labels):
    left, right = labels['left'], labels['right']
    positive = logits[left, right]
    row_valid, col_valid = labels['row_valid'], labels['col_valid']
    negatives = torch.cat((logits[left[row_valid], labels['row_other'][row_valid]],
                           logits[labels['col_other'][col_valid], right[col_valid]]))
    anchor = torch.cat((positive[row_valid], positive[col_valid]))
    confidence = labels['confidence']
    contrast_weight = torch.cat((confidence[row_valid], confidence[col_valid]))
    ranking = (F.softplus(.5 + negatives - anchor) * contrast_weight).mean()
    # Weak cross-view positives stay close to unknown instead of hard identity labels.
    pos_bce = F.binary_cross_entropy_with_logits(positive, .5 + .45 * confidence, reduction='none')
    neg_bce = F.binary_cross_entropy_with_logits(negatives, .2 - .15 * contrast_weight, reduction='none')
    classification = ((pos_bce * confidence).mean() + (neg_bce * contrast_weight).mean()) / 2
    accuracy = (anchor > negatives).float().mean()
    return classification, ranking, accuracy


def training_loss(head, record, device):
    batch_terms = []
    for base, left, right, changed_left, changed_right, labels in record:
        base, left, right, changed_left, changed_right = [
            x.to(device) for x in (base, left, right, changed_left, changed_right)]
        labels = {key: value.to(device) for key, value in labels.items()}
        _, logits, correction = head(base, left, right, return_aux=True)
        _, _, changed = head(base, changed_left, changed_right, return_aux=True)
        classification, ranking, accuracy = _comparison_terms(logits, labels)
        consistency = F.smooth_l1_loss(changed, correction.detach(), beta=.5)
        regularization = correction.square().mean()
        loss = classification + .5 * ranking + .1 * consistency + .025 * regularization
        batch_terms.append(torch.stack((loss, classification, ranking, consistency, regularization, accuracy)))
    return torch.stack(batch_terms).mean(0)


NAMES = ('loss', 'classification', 'ranking', 'intervention_consistency', 'correction_penalty', 'rival_accuracy')


def fit(paths, epochs, device, folder, competition=True):
    if not paths or epochs < 1:
        raise ValueError('Calibration requires training comparisons and at least one epoch.')
    torch.manual_seed(42)
    head = CalibratorV2(competition=competition).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    rng = random.Random(42)
    order = list(paths)
    # A fixed in-training probe separates loss changes from shuffling or online parameter updates.
    probe = [torch.load(paths[i], map_location='cpu', weights_only=True)
             for i in range(0, len(paths), max(1, (len(paths) + 31) // 32))]

    def probe_terms():
        with torch.no_grad():
            return torch.stack([training_loss(head, sample, device) for sample in probe]).mean(0).tolist()

    head.eval()
    with (folder / 'train.csv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('epoch', 'windows', *NAMES, *('probe_' + name for name in NAMES)))
        writer.writerow((0, 0, *([''] * len(NAMES)), *probe_terms()))
        for epoch in range(1, epochs + 1):
            rng.shuffle(order)
            total = torch.zeros(len(NAMES), device=device)
            head.train()
            for path in order:
                record = torch.load(path, map_location='cpu', weights_only=True)
                terms = training_loss(head, record, device)
                if not torch.isfinite(terms).all():
                    raise FloatingPointError(str(path))
                optimizer.zero_grad(set_to_none=True)
                terms[0].backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += terms.detach()
            head.eval()
            probe_values = probe_terms()
            writer.writerow((epoch, len(order), *(total / len(order)).tolist(), *probe_values))
            stream.flush()
            print('CSEAC v2 epoch', epoch, '/', epochs, 'probe loss', f'{probe_values[0]:.5f}',
                  'probe rival accuracy', f'{probe_values[-1]:.2%}', flush=True)
    path = folder / 'head.pt'
    pending = path.with_suffix('.tmp')
    torch.save(head.state_dict(), pending)
    pending.replace(path)
    return head.eval()
