"""Recover additional identity pairs when short tracks agree on both sides."""
from collections import Counter
from functools import lru_cache

import torch

from ag_star.models.cvsr import local_agreement, local_scores, pseudo_targets, rankings
from ag_star.data import pack
from ag_star.models.heads import encode, globals_of
from ag_star.runtime import json_save, read, torch_read, torch_save
from cseac_tracking import temporal_links
from train_cseac_v2 import MIN_PROPOSAL_MARGIN, MAX_RIVAL_BOX_IOU, _axis_margin


def anchor_matches(left, right):
    similarity = globals_of(left) @ globals_of(right).T
    margin = torch.minimum(_axis_margin(similarity), _axis_margin(similarity.T).T)
    accepted = (similarity > 0) & (margin >= MIN_PROPOSAL_MARGIN)
    if similarity.numel() == 1:
        accepted.zero_()
    return accepted & local_agreement(local_scores(left, right))


def add_labels(pos, neg, overlaps, supported):
    known_left, known_right = (pos > 0).any(1), (pos > 0).any(0)
    pairs = supported & ~known_left[:, None] & ~known_right[None, :]
    # Two supported identities may serve as rivals only when each has a unique partner.
    pairs &= (pairs.sum(1, keepdim=True) == 1) & (pairs.sum(0, keepdim=True) == 1)
    confirmed_left = known_left | pairs.any(1)
    confirmed_right = known_right | pairs.any(0)
    updated_pos, updated_neg = pos.clone(), neg.clone()
    for i, j in zip(*torch.where(pairs)):
        row_neg = confirmed_right & (overlaps[1][j] <= MAX_RIVAL_BOX_IOU)
        col_neg = confirmed_left & (overlaps[0][i] <= MAX_RIVAL_BOX_IOU)
        if row_neg.any() or col_neg.any():
            updated_pos[i, j] = .5
            updated_neg[i, row_neg] = updated_neg[i, row_neg].clamp_min(.5)
            updated_neg[col_neg, j] = updated_neg[col_neg, j].clamp_min(.5)
    updated_neg[updated_pos > 0] = 0
    return updated_pos, updated_neg


def support_from_side(seq, target_index, direction, cameras, target, group_map, features_at):
    support = torch.zeros((len(target[0]), len(target[1])), dtype=torch.bool)
    indices = [torch.arange(len(boxes)) for boxes in target]
    valid = [torch.ones(len(boxes), dtype=torch.bool) for boxes in target]
    boxes = target
    for distance in (1, 2):
        index = target_index + distance * direction
        if (index < 0 or index >= len(seq)
                or seq.frames[index] != seq.frames[target_index] + distance * direction
                or not all(camera in group_map(index) for camera in cameras)):
            break
        anchor, matches = features_at(index, cameras)
        links = [temporal_links(src, dst) for src, dst in zip(boxes, anchor)]
        valid = [keep & ok[old] for old, keep, (_, ok) in zip(indices, valid, links)]
        if not all(keep.any() for keep in valid):
            break
        indices = [link[old] for old, (link, _) in zip(indices, links)]
        left, right = indices
        support |= matches[left[:, None], right[None, :]] & valid[0][:, None] & valid[1][None, :]
        boxes = anchor
    return support


def ranking_counts(pos, neg, score):
    total = wrong = 0
    for s, p, n in ((score, pos, neg), (score.T, pos.T, neg.T)):
        rows, good, rival = rankings(s, p, n)
        total += len(rows)
        wrong += int((s[rows, good] <= s[rows, rival]).sum())
    return total, wrong


@torch.no_grad()
def mine_window(seq, index, records, group_map, features_at, version):
    identities, corrections, stats = [], [], Counter()
    for record in records:
        base, left, right, _, _, labels, _, overlaps, *_ = record
        pos, neg = pseudo_targets(base, left, right, labels, overlaps, local_filter=False)
        new_pos, new_neg = pos, neg
        if not ((pos > 0).any(1).all() or (pos > 0).any(0).all()):
            target_index = index + record[-1]
            cameras = record[-2]
            views = group_map(target_index)
            target = tuple(torch.as_tensor(views[camera][1], dtype=torch.float32) for camera in cameras)
            if tuple(map(len, target)) != tuple(pos.shape):
                raise ValueError(f"Cached boxes differ from training data: {seq.scene} {seq.frames[target_index]}")
            before = support_from_side(seq, target_index, -1, cameras, target, group_map, features_at)
            if before.any():
                after = support_from_side(seq, target_index, 1, cameras, target, group_map, features_at)
                new_pos, new_neg = add_labels(pos, neg, record[7], before & after)
        dual_frame = int((pos > 0).sum())
        added = int((new_pos > 0).sum()) - dual_frame
        short_track_only = (new_pos > 0) & (pos == 0)
        cvsr_pos, cvsr_neg = pseudo_targets(base, left, right, labels, overlaps)
        corrections_pos, corrections_neg = add_labels(cvsr_pos, cvsr_neg, overlaps, short_track_only)
        total, wrong = ranking_counts(corrections_pos, corrections_neg, base)
        stats.update(double_frame_raw_positives=len(record[5]["left"]), double_frame_positives=dual_frame,
                     added_positives=added, cvsr_comparisons=total, cvsr_fc_wrong_or_tied=wrong,
                     cvsr_double_frame_positives=int((cvsr_pos > 0).sum()),
                     cvsr_added_positives=int((corrections_pos > 0).sum() - (cvsr_pos > 0).sum()),
                     pair_frame_blocks=1, pair_frames_with_additions=int(added > 0))
        identity = identity_labels(record, new_pos, new_neg, short_track_only)
        if len(identity["left"]) != len(labels["left"]) + added:
            raise ValueError("The recorded short-track count is not the count used in the identity loss")
        identities.append(identity)
        corrections.append((corrections_pos, corrections_neg, {version: base}))
    stats["windows_with_additions"] = int(stats["added_positives"] > 0)
    return {"identity": identities, "corrections": corrections, "stats": dict(stats)}


def build_tracklet_cache(model, fitting, norms, device, paths, directory, *, version):
    directory.mkdir(parents=True, exist_ok=True)
    destinations = {path: directory / path.name for path in paths}
    marker = directory / "summary.json"
    if marker.is_file() and all(p.is_file() for p in destinations.values()):
        return destinations, read(marker)
    by_name = {path.name: path for path in paths}
    summary, processed = Counter(), 0
    for seq in fitting:
        @lru_cache(maxsize=6)
        def group_map(i):
            return {g[0]: g for g in seq[i][1] if len(g[1])}

        @lru_cache(maxsize=6)
        def encoded_views(i):
            available = group_map(i)
            crops, boxes, sizes = pack(list(available.values()), device)
            features, _ = encode(model, crops, boxes[:, 3], norms, trees=False)
            return {camera: (box, feature) for camera, box, feature in
                    zip(available, boxes.cpu().split(sizes), features.split(sizes))}

        @lru_cache(maxsize=60)
        def features_at(i, cameras):
            views = encoded_views(i)
            boxes, features = zip(*(views[camera] for camera in cameras))
            return boxes, anchor_matches(*features)

        for index in range(0, len(seq) - 1, 2):
            path = by_name.get(f"{seq.scene}-{seq.frames[index]:06d}.pt")
            if path is None:
                continue
            output = destinations[path]
            if output.is_file():
                stats = torch_read(output)["stats"]
            else:
                value = mine_window(seq, index, torch_read(path), group_map, features_at, version)
                torch_save(output, value)
                stats = value["stats"]
            summary.update(stats)
            processed += 1
            if processed % 500 == 0 or processed == len(paths):
                print(f"CVSR supervision {processed}/{len(paths)} windows, "
                      f"{summary['added_positives']} added positives", flush=True)
        group_map.cache_clear()
        encoded_views.cache_clear()
        features_at.cache_clear()
    if processed != len(paths):
        raise ValueError("Some cached windows are outside the current training partition")
    total = summary["double_frame_positives"] + summary["added_positives"]
    result = dict(summary, examined_windows=processed, total_positives=total,
                  double_frame_fraction=summary["double_frame_positives"] / total if total else 0.,
                  short_track_fraction=summary["added_positives"] / total if total else 0.)
    json_save(marker, result)
    return destinations, result


def identity_labels(record, positives, negatives, short_track_only):
    """Keep base labels and append only the independently confirmed short-track pairs."""
    labels, similarity = record[5:7]
    left, right = torch.where(short_track_only)
    if not len(left):
        return labels
    row_rivals = negatives[left] > 0
    col_rivals = negatives[:, right] > 0
    extra = dict(left=left, right=right, confidence=positives[left, right],
                 row_other=similarity[left].masked_fill(~row_rivals, -torch.inf).argmax(1),
                 col_other=similarity[:, right].masked_fill(~col_rivals, -torch.inf).argmax(0),
                 row_valid=row_rivals.any(1), col_valid=col_rivals.any(0))
    return {key: torch.cat((val, extra[key])) for key, val in labels.items()}
