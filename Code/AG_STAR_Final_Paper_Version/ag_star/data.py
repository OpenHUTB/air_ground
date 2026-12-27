"""Use the official MvMHAT manifest and the existing portable CVMHT group list."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from ag_star.runtime import TRAINING, tracker_api, read, sha

SMOKE_FRAMES = 24
from datasets.windows import Windows
from cvmht_split import fingerprints, verify


def rows_for(path, frames, with_ids):
    """Identity fields remain unread for every fitting and adaptation partition."""
    rows = defaultdict(list)
    selected = set(frames)
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            fields = line.strip().split(",")
            if not fields[0]:
                continue
            frame = int(float(fields[0]))
            if frame not in selected:
                continue
            box = list(map(float, fields[2:6]))
            if min(box[2:]) > 0:
                rows[frame].append([int(float(fields[1])) if with_ids else -1, *box])
    return rows


class MvFrames(Windows):
    def __init__(self, root, scene, records, cameras, with_ids):
        self.scene, self.step = scene, 1
        self.frames = [r["frame"] for r in records]
        self.paths = {c: {} for c in cameras}
        for record in records:
            for camera, name in record["images"].items():
                self.paths[camera][record["frame"]] = root / scene / camera / "images" / name
        self.gt = {c: rows_for(root / scene / c / "gt_det/anno.txt", self.frames, with_ids) for c in cameras}
        self.boxes = self.gt
        self.annotation_files = [root / scene / c / "gt_det/anno.txt" for c in cameras]


class CVFrames(tracker_api.TestGroup):
    def __init__(self, group, frames, with_ids):
        self.include_ids = False
        self.scene = group["name"]
        self.frames = list(frames)
        self.paths = {c: Path(s["image_directory"]) for c, s in group["streams"].items()}
        self.annotation_files = [Path(s["annotation"]) for s in group["streams"].values()]
        self.gt = {c: rows_for(Path(s["annotation"]), self.frames, with_ids)
                   for c, s in group["streams"].items()}

    def __getitem__(self, index):
        frame = self.frames[index]
        height, width = self.crop_hw
        groups = []
        for camera, directory in self.paths.items():
            path = directory / f"{frame:04d}.jpg"
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable image: {path}")
            h, w = image.shape[:2]
            boxes, crops = [], []
            for _, x, y, bw, bh in self.gt[camera].get(frame, ()):
                left, top = max(0, int(x)), max(0, int(y))
                right, bottom = min(w, int(x + bw)), min(h, int(y + bh))
                if right <= left or bottom <= top:
                    continue
                crop = image[top:bottom, left:right]
                if self.resize == "pil":
                    crop = np.asarray(Image.fromarray(crop[:, :, ::-1]).resize(
                        (width, height), Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR))
                else:
                    crop = cv2.resize(crop, (width, height))[:, :, ::-1]
                crops.append(crop.transpose(2, 0, 1))
                boxes.append([x, y, bw, bh])
            groups.append((camera, boxes, np.stack(crops) if crops else np.empty((0, 3, height, width), np.uint8)))
        return frame, groups


def agped_sets(manifest, root, smoke):
    spec = read(manifest)
    if spec["image_name_digits"] != 4 or len(spec["sequences"]) != 24:
        raise ValueError("Expected the existing 24-clip AGPedTrack-Sim export.")
    fitting, testing = [], []
    for record in spec["sequences"][:1] if smoke else spec["sequences"]:
        group = {"name": record["group"], "streams": {}}
        for view in record["cameras"]:
            if view["frames"] != 800 or view["image_extension"] != ".jpg":
                raise ValueError(f"Unexpected AGPedTrack-Sim image format in {record['group']}")
            camera_root = root / record["group"] / view["directory"]
            annotation = camera_root / "gt_det/anno.txt"
            if sha(annotation) != view["annotation_sha256"]:
                raise ValueError(f"AGPedTrack-Sim annotation hash mismatch: {annotation}")
            images = camera_root / view["image_directory"]
            available = {p.name for p in images.glob("*.jpg")}
            missing = {f"{frame:04d}.jpg" for frame in range(1, 801)} - available
            if missing:
                raise FileNotFoundError(f"Missing {len(missing)} images in {images}, starting at {min(missing)}")
            group["streams"][view["name"]] = {"image_directory": str(images), "annotation": str(annotation)}
        if len(group["streams"]) not in (4, 5):
            raise ValueError(f"Unexpected camera inventory in {record['group']}")
        fitting.append(CVFrames(group, range(1, 1 + (SMOKE_FRAMES if smoke else 544)), False))
        testing.append(CVFrames(group, range(545, 545 + (SMOKE_FRAMES if smoke else 256)), True))
    return fitting, testing


def verify_image_isolation(fitting, testing):
    """Same bytes imply the same size, so hash only sizes present in both partitions."""
    buckets = defaultdict(lambda: ([], []))
    for part, sequences in enumerate((fitting, testing)):
        for sequence in sequences:
            for stream in sequence.paths.values():
                paths = (stream.values() if isinstance(stream, dict) else
                         (stream / f"{frame:04d}.jpg" for frame in sequence.frames))
                for path in paths:
                    buckets[path.stat().st_size][part].append(path)

    def match(bucket):
        training, testing = bucket
        train_hashes = {sha(path): path for path in training}
        for candidate in testing:
            original = train_hashes.get(sha(candidate))
            if original is not None:
                return original, candidate
        return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        for duplicate in executor.map(match, (bucket for bucket in buckets.values() if all(bucket))):
            if duplicate:
                raise ValueError(f"Training and test share an image: {duplicate}")
    return 0


def camera_pairs(sequence, frame, first, second):
    if second[0] != frame + 1:
        raise ValueError(f"Unpaired frame in {sequence.scene}: {frame}/{second[0]}")
    a, b = ({g[0]: g for g in items if len(g[1])} for items in (first, second[1]))
    return [(left, right) for left, right in combinations(sequence.paths, 2)
            if left in a and right in a and left in b and right in b]


def tail_cut(size):
    # Historical CVSR holds out the last 15% of each source sequence.
    return (int(.85 * size) // 2) * 2


def mvmhat_sets(manifest, root, smoke, *, holdout_validation=True):
    records, seen = defaultdict(list), set()
    spec = read(manifest)
    for item in spec["frames"]:
        key = item["sequence"], item["frame"]
        if key in seen or item["split"] not in ("train", "test"):
            raise ValueError(f"Invalid or duplicate MvMHAT sample: {key}")
        seen.add(key)
        records[item["sequence"], item["split"]].append(item)
    fit, val, test = [], [], []
    for scene, cameras in spec["image_sizes"].items():
        source = sorted(records[scene, "train"], key=lambda r: r["frame"])
        final = sorted(records[scene, "test"], key=lambda r: r["frame"])
        cut = tail_cut(len(source)) if holdout_validation else len(source)
        fit.append(MvFrames(root, scene, source[:min(cut, SMOKE_FRAMES) if smoke else cut], cameras, False))
        if holdout_validation:
            val.append(MvFrames(root, scene, source[cut:cut + SMOKE_FRAMES] if smoke else source[cut:], cameras, True))
        test.append(MvFrames(root, scene, final[:SMOKE_FRAMES] if smoke else final, cameras, True))
        if smoke:
            break
    return fit, val, test


def cvmht_sets(manifest, root, smoke, *, holdout_validation=True):
    """Use the CVMHT frame_sel split, optionally holding out validation in its training prefix."""
    spec = read(manifest)
    groups = spec["groups"]
    for group in groups:
        name = group["name"]
        if set(group["streams"]) != {"top", "hor"}:
            raise ValueError(f"Unexpected CVMHT camera list: {name}")
        group["streams"] = {camera: group["streams"][camera] for camera in ("top", "hor")}
        for camera, stream in group["streams"].items():
            annotation = root.parent / "annotations" / f"{name}_{camera}.txt"
            # Keep existing installations with the bundled CVMHT labels usable.
            if not annotation.is_file():
                previous = TRAINING / "data/annotations" / annotation.name
                if not previous.is_file():
                    raise FileNotFoundError(f"Missing {annotation}. Run python run.py prepare-cvmht first.")
                annotation = previous
            if sha(annotation) != stream["annotation_sha256"]:
                raise ValueError(f"CVMHT annotation hash mismatch: {annotation}")
            candidates = [root / name / name / "frame_sel" / camera, root / name / "frame_sel" / camera]
            image_dir = next((path for path in candidates if path.is_dir()), None)
            if image_dir is None:
                raise FileNotFoundError(f"CVMHT frame_sel stream not found: {candidates}")
            stream.update(annotation=str(annotation), image_directory=str(image_dir))

    audit = {}
    validation_frames = {group["name"]: group["train_frames"][tail_cut(len(group["train_frames"])):]
                         for group in groups} if holdout_validation else {}
    if smoke:
        hashes, validation_hashes = {}, set()
        groups = groups[:3]
    else:
        print("Verifying CVMHT frame_sel image inventory and partition isolation", flush=True)
        hashes = dict(fingerprints(groups))
        audit = verify(spec, hashes)
        validation_hashes = {image_hash for name, frames in validation_frames.items()
                             for frame in frames for image_hash in hashes[name, frame]}
    fit, val, test = [], [], []
    removed = 0
    for group in groups:
        name = group["name"]
        source = group["train_frames"]
        valid = validation_frames.get(name, [])
        prefix = source[:len(source) - len(valid)]
        allowed = [frame for i in range(0, len(prefix), 2) for frame in prefix[i:i + 2]
                   if not validation_hashes.intersection(
                       hashes.get((name, prefix[i]), ()) + hashes.get((name, prefix[i + 1]), ()))]
        removed += len(prefix) - len(allowed)
        fit.append(CVFrames(group, allowed[:SMOKE_FRAMES] if smoke else allowed, False))
        if holdout_validation:
            val.append(CVFrames(group, valid[:SMOKE_FRAMES] if smoke else valid, True))
        final = group["test_frames"]
        if not smoke or group is groups[0]:
            test.append(CVFrames(group, final[:SMOKE_FRAMES] if smoke else final, True))
    if smoke:
        # Smoke runs audit the actual subset. Formal runs verify the entire inventory above.
        def image_hashes(sequences):
            return {sha(directory / f"{frame:04d}.jpg")
                    for seq in sequences for directory in seq.paths.values() for frame in seq.frames}

        train_images, val_images, test_images = map(image_hashes, (fit, val, test))
        if (train_images & val_images) or (train_images & test_images) or (val_images & test_images):
            raise ValueError("CVMHT smoke partitions share an image")
        audit["shared_image_sha256"] = 0
    audit.update(validation_duplicate_fit_frames_removed=removed,
                 source_train_frames=sum(len(group["train_frames"]) for group in spec["groups"]),
                 source_test_frames=sum(len(group["test_frames"]) for group in spec["groups"]))
    return fit, val, test, audit


def partition_record(sets):
    value = {}
    for part, sequences in sets.items():
        if not sequences:
            raise ValueError(f"Empty partition: {part}")
        value[part] = {seq.scene: {"frames": seq.frames, "cameras": list(seq.paths),
                                  "annotation_sha256": [sha(p) for p in seq.annotation_files]}
                       for seq in sequences}
    return value


def training_pair(seq, i, *, all_views=False, frame_at=None):
    frame, first = seq[i] if frame_at is None else frame_at(i)
    next_frame, second = seq[i + 1] if frame_at is None else frame_at(i + 1)
    if next_frame != frame + 1:
        raise ValueError(f"Unpaired frame in {seq.scene}: {frame}/{next_frame}")
    a, b = ({g[0]: g for g in items if len(g[1])} for items in (first, second))
    views = [camera for camera in seq.paths if camera in a and camera in b]
    if len(views) < 2:
        return frame, ()
    if not all_views:
        pairs = [(c, d) for j, c in enumerate(views) for d in views[j + 1:]]
        views = pairs[(i // 2) % len(pairs)]
    return frame, tuple(g[c] for g in (a, b) for c in views)


def training_pairs(sequences, *, all_views=False):
    for seq in sequences:
        for i in range(0, len(seq) - 1, 2):
            frame, groups = training_pair(seq, i, all_views=all_views)
            yield seq.scene, frame, groups


def pack(groups, device):
    crops = torch.as_tensor(np.concatenate([g[2] for g in groups]), device=device).float().div_(255)
    boxes = crops.new_tensor([box for g in groups for box in g[1]])
    return crops, boxes, [len(g[1]) for g in groups]


def subsets(values, sizes):
    fixed, tree = values
    return list(zip(fixed.split(sizes), zip(*(v.split(sizes) for v in tree)))) if tree else [
        (part, ()) for part in fixed.split(sizes)
    ]
