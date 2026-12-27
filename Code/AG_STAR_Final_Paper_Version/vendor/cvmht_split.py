"""Build and verify one synchronized temporal split across all CVMHT video pairs."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import ceil
import os
from pathlib import Path
import sys

SERVER = Path(__file__).resolve().parent
TRAINING = SERVER / "MvMHATpp_Lite" / "pretraining_CVMHT_AAAI20"
SPLIT = TRAINING / "data/dataset_split.json"
sys.path.insert(0, str(TRAINING / "code"))
from portable_paths import relocate_split_paths

TRAIN_FRACTION = 17400 / (17400 + 8200)
PROTOCOL = "cvmht_synchronized_prefix_tail_hash_exclusion"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n",
                       encoding="utf-8")
    pending.replace(path)


def manifest_at(data_root, manifest_path=SPLIT):
    os.environ["CVMHT_DATA_ROOT"] = str(Path(data_root).resolve(strict=True))
    return relocate_split_paths(read(manifest_path), TRAINING, SERVER)


def fingerprints(groups):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for group in groups:
            views = [Path(group["streams"][camera]["image_directory"]) for camera in ("top", "hor")]
            keys = [directory / f"{frame:04d}.jpg"
                    for frame in range(1, group["frames"] + 1) for directory in views]
            hashes = iter(pool.map(sha, keys))
            for frame in range(1, group["frames"] + 1):
                yield (group["name"], frame), (next(hashes), next(hashes))


def fingerprint_digest(digests):
    summary = hashlib.sha256()
    for key, pair in digests.items():
        summary.update(f"{key[0]}|{key[1]}|{pair[0]}|{pair[1]}\n".encode())
    return summary.hexdigest()


def aligned_cuts(groups, digests):
    """Translate duplicated camera frames onto the same timeline before cutting."""
    links = defaultdict(dict)
    first = {}
    for (name, frame), views in digests.items():
        for content in views:
            other, source_frame = first.setdefault(content, (name, frame))
            if name != other:
                delta = source_frame-frame
                if links[other].setdefault(name, delta) != delta:
                    raise ValueError(f"Inconsistent shared-frame offsets: {other} and {name}")
                links[name][other] = -delta
    lengths = {g["name"]:g["frames"] for g in groups}
    offsets, cuts = {}, {}
    for name in lengths:
        if name in offsets:
            continue
        component = [name]
        offsets[name] = 0
        for current in component:
            for other, delta in links[current].items():
                offset = offsets[current]+delta
                if other not in offsets:
                    offsets[other] = offset
                    component.append(other)
                elif offsets[other] != offset:
                    raise ValueError("Inconsistent shared-camera timeline")
        # Keep at least 20% of every video pair on each side when bounding a shared cut.
        reserve = {g:2*ceil(lengths[g]*.20/2) for g in component}
        lower = max(offsets[g]+reserve[g] for g in component)
        upper = min(offsets[g]+lengths[g]-reserve[g] for g in component)
        target = (sum(lengths[g]*TRAIN_FRACTION+offsets[g] for g in component)
                  / len(component))
        time_cut = min(2*(upper//2), max(2*ceil(lower/2), 2*round(target/2)))
        if time_cut < lower or time_cut > upper:
            raise ValueError(f"No shared temporal split can cover every stream: {component}")
        cuts.update({g:time_cut-offsets[g] for g in component})
    return cuts


def build(source, data_root, output):
    manifest = read(source)
    resolved = manifest_at(data_root, source)
    digests = dict(fingerprints(resolved["groups"]))
    cuts = aligned_cuts(manifest["groups"], digests)
    test_hashes = {h for (name, frame), hashes in digests.items() if frame > cuts[name] for h in hashes}
    for group in manifest["groups"]:
        name = group["name"]
        cutoff = cuts[name]
        group["target_train_end"] = cutoff
        group["test_frames"] = list(range(cutoff + 1, group["frames"] + 1))
        group["train_frames"] = [
            f for start in range(1, cutoff, 2)
            if not test_hashes.intersection(digests[name, start] + digests[name, start + 1])
            for f in (start, start + 1)
        ]
    names = [group["name"] for group in manifest["groups"]]
    split = {k: manifest[k] for k in ("dataset", "camera_order", "identity_mapping", "groups")}
    split.update(official_split=False, split_protocol=PROTOCOL, train=names, test=names,
                 target_train_fraction=TRAIN_FRACTION, image_inventory_sha256=fingerprint_digest(digests))
    audit = verify(split, digests)
    save(output, split)
    return audit


def verify(split, digests):
    if split.get("split_protocol") != PROTOCOL:
        raise ValueError("Expected the new CVMHT temporal split.")
    if fingerprint_digest(digests) != split["image_inventory_sha256"]:
        raise ValueError("CVMHT image inventory differs from the audited split.")
    names = [g["name"] for g in split["groups"]]
    if len(names) != 15 or set(split["train"]) != set(names) or set(split["test"]) != set(names):
        raise ValueError("Expected all 15 video pairs in both temporal partitions.")
    train_hashes, test_hashes = set(), set()
    rows = {}
    for g in split["groups"]:
        name, cutoff = g["name"], g["target_train_end"]
        train, test = g["train_frames"], g["test_frames"]
        if (not train or not test or cutoff % 2 or len(train) % 2 or train != sorted(set(train))
                or any(not (1 <= a <= cutoff and a % 2 == 1 and b == a + 1 <= cutoff)
                       for a, b in zip(train[::2], train[1::2]))
                or test != list(range(cutoff + 1, g["frames"] + 1))):
            raise ValueError(f"Invalid time split for {name}.")
        train_hashes.update(h for frame in train for h in digests[name, frame])
        test_hashes.update(h for frame in test for h in digests[name, frame])
        rows[name] = dict(train=len(train), test=len(test), excluded_train=cutoff-len(train),
                          first_test_frame=test[0], last_test_frame=test[-1])
    overlap = train_hashes.intersection(test_hashes)
    if overlap:
        raise ValueError(f"Found {len(overlap)} images shared between train and test.")
    return dict(train_frames=sum(r["train"] for r in rows.values()),
                test_frames=sum(r["test"] for r in rows.values()),
                excluded_train_frames=sum(r["excluded_train"] for r in rows.values()),
                shared_image_sha256=len(overlap), groups=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--source", type=Path, help="Build from the archived CVMHT full inventory")
    parser.add_argument("--output", default=SPLIT, type=Path)
    args = parser.parse_args()
    if args.source:
        audit = build(args.source, args.data_root, args.output)
    else:
        split = manifest_at(args.data_root, args.output)
        audit = verify(split, dict(fingerprints(split["groups"])))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
