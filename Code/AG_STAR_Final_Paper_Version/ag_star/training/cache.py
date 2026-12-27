"""Shared caches from original CVSR supervision and frozen region counterfactuals."""
from collections import Counter, defaultdict
from itertools import combinations

import torch

from ag_star.data import camera_pairs, pack, subsets
from ag_star.training.gain import build_labels
from ag_star.models.heads import encode, encode_trees, globals_of
from ag_star.runtime import json_save, read, torch_read, torch_save
from association.matrix import affinity
from cseac_tracking import temporal_links
from cseac_v2 import intervene
from train_cseac_v2 import _box_iou, score_targets


@torch.no_grad()
def records(model, groups, norms, device, *, trees=True):
    crops, boxes, sizes = pack(groups, device)
    fixed, patches = encode(model, crops, boxes[:, 3], norms, trees=trees, defer_trees=trees)
    cls = globals_of(fixed).to(device)
    split_boxes = boxes.split(sizes)
    cosine, _, affinity_matrix = affinity(cls, sizes)
    slices, start = [], 0
    for size in sizes:
        slices.append(slice(start, start + size))
        start += size
    targets = []
    views = len(groups) // 2
    for left, right in combinations(range(views), 2):
        camera_pair = (groups[left][0], groups[right][0])
        for time_index in (0, 1):
            a, b = left + time_index * views, right + time_index * views
            c, d = left + (1 - time_index) * views, right + (1 - time_index) * views
            current = cosine[slices[a], slices[b]]
            adjacent = cosine[slices[c], slices[d]]
            here = (split_boxes[a], split_boxes[b])
            there = (split_boxes[c], split_boxes[d])
            labels, _, _ = score_targets(current, adjacent, here, there)
            if labels is not None:
                links = [temporal_links(src, dst)[1].cpu() for src, dst in zip(here, there)]
                targets.append((a, b, {k: v.cpu() for k, v in labels.items()}, current.cpu(),
                                [_box_iou(x).cpu() for x in here], links, camera_pair, time_index))
    if not targets:
        return []
    raw = model.stan(affinity_matrix[None])[0]
    base = ((raw + raw.T) / 2).cpu()
    # Keep appearance extraction shared with the frozen CLS teacher.
    clean = subsets((fixed, encode_trees(patches, device) if trees else ()), sizes)
    altered = subsets(encode(model, intervene(crops), boxes[:, 3], norms, trees=trees), sizes)
    return [(base[slices[a], slices[b]].clone(), clean[a], clean[b], altered[a], altered[b],
             labels, cosine, iou, links, pair, time)
            for a, b, labels, cosine, iou, links, pair, time in targets]



def build_training_cache(model, fitting, norms, device, directory, *, trees=True):
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "index.json"
    if index.is_file():
        paths = [directory / name for name in read(index)["eligible"]]
        if all(p.is_file() for p in paths):
            print(f"Reusing {len(paths)} cached training windows", flush=True)
            return paths
    eligible, attempted = [], 0
    for seq in fitting:
        for i in range(0, len(seq) - 1, 2):
            frame = seq.frames[i]
            attempted += 1
            path = directory / f"{seq.scene}-{frame:06d}.pt"
            if path.is_file():
                has_records = True
            elif path.with_suffix(".empty").is_file():
                has_records = False
            else:
                first, second = seq[i][1], seq[i + 1]
                pairs = camera_pairs(seq, frame, first, second)
                cameras = {camera for pair in pairs for camera in pair}
                groups = [item for items in (first, second[1]) for item in items if item[0] in cameras]
                result = records(model, groups, norms, device, trees=trees) if pairs else []
                has_records = bool(result)
                if has_records:
                    torch_save(path, result)
                else:
                    temp = path.with_suffix(".empty")
                    temp.touch()
                    temp.replace(path)
            if has_records:
                eligible.append(path)
            if attempted % 100 == 0:
                print(f"Frozen training cache {attempted} windows, {len(eligible)} eligible", flush=True)
    if not eligible:
        raise RuntimeError("No training windows have valid frozen pseudo labels")
    json_save(index, {"attempted": attempted, "eligible": [p.name for p in eligible]})
    return eligible


def label_summary(items):
    bins = defaultdict(Counter)
    for item in items:
        key = (f'regions={item["region_count"]},depth={item["depth"]},'
               f'area=2^{item["area"].bit_length() - 1}')
        bins[key].update(count=1, accepted=int(item["weight"] > 0),
                         merge=int(item["delta"] > 0), delta_sum=item["delta"],
                         abs_delta_sum=abs(item["delta"]))
    return {k: dict(v) for k, v in bins.items()}


def build_gain_cache(paths, directory, *, smoke=False):
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "index.json"
    outputs = {p: directory / p.name for p in paths}
    if index.is_file() and all(p.is_file() for p in outputs.values()):
        if not read(index)["totals"].get("accepted", 0) and not smoke:
            raise RuntimeError(f"No reliable frozen region-gain labels: {index}")
        print(f"Reusing frozen gain labels from {directory}", flush=True)
        return outputs
    total, grouped, examples = Counter(), defaultdict(Counter), {}
    for step, (path, output) in enumerate(outputs.items(), 1):
        if output.is_file():
            value = torch_read(output)
        else:
            accepted, all_entries, report = [], [], Counter()
            for block, (_, left, right, _, _, targets, current, iou, links, camera_pair, time_index) in enumerate(torch_read(path)):
                labels, counts = build_labels(left[1], right[1], targets, iou, current, links)
                for sample in labels[0] + labels[1]:
                    sample.update(window=path.stem, block=block, cameras=list(camera_pair), time_index=time_index)
                    all_entries.append(sample)
                accepted.append([[item for item in side if item["weight"] > 0] for side in labels])
                report.update(counts)
            cases = {}
            for direction in ("merge", "split", "duplicate", "ambiguous"):
                found = [item for item in all_entries if (
                    (direction == "merge" and item["weight"] > 0 and item["delta"] > 0)
                    or (direction == "split" and item["weight"] > 0 and item["delta"] < 0)
                    or (direction == "duplicate" and item["duplicate_similarity"] >= .995)
                    or (direction == "ambiguous" and item["weight"] == 0)
                )]
                if found:
                    cases[direction] = max(found, key=lambda x: abs(x["delta"]))
            value = dict(accepted=accepted, counts=dict(report), bins=label_summary(all_entries), cases=cases)
            torch_save(output, value)
        total.update(value["counts"])
        for key, counts in value["bins"].items():
            grouped[key].update(counts)
        for key, sample in value["cases"].items():
            if key not in examples or abs(sample["delta"]) > abs(examples[key]["delta"]):
                examples[key] = sample
        if step % 100 == 0:
            print(f"Frozen merge/split labels {step}/{len(paths)} windows", flush=True)
    json_save(index, {"totals": dict(total), "bins": {k: dict(v) for k, v in grouped.items()},
                      "examples": examples})
    if not total["accepted"] and not smoke:
        raise RuntimeError(f"No reliable frozen region-gain labels: {dict(total)}")
    return outputs
