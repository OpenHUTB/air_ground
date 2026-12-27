"""Read synchronized windows from the shared MvMHAT manifest."""
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset




def read_rows(path):
    rows = defaultdict(list)
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                frame, identity, x, y, w, h, *other = map(float, line.split(","))
                if w > 0 and h > 0:
                    rows[int(frame)].append([int(identity), x, y, w, h, *other[:1]])
    return rows


class Windows(Dataset):
    def __init__(self, root, scene, split, records, cameras, detections="gt", limit=None):
        self.scene = scene
        self.train = split == "train"
        self.step = 2 if self.train else 1
        ordered = sorted(records, key=lambda row: row["frame"])
        if limit is not None:
            ordered = ordered[:limit * self.step]
        self.frames = [row["frame"] for row in ordered]
        if self.train and (
            len(self.frames) % 2
            or any(b != a + 1 for a, b in zip(self.frames[::2], self.frames[1::2]))
        ):
            raise ValueError(f"Scene {scene} has an incomplete adjacent-frame training pair")
        self.paths = {view: {} for view in cameras}
        for row in ordered:
            for view, name in row["images"].items():
                self.paths[view][row["frame"]] = root / scene / view / "images" / name
        self.gt = {}
        self.boxes = {}
        for view in cameras:
            annotation = root / scene / view / "gt_det"
            self.gt[view] = read_rows(annotation / "anno.txt")
            self.boxes[view] = self.gt[view] if self.train or detections == "gt" else read_rows(
                annotation / "det_res.txt"
            )

    def __len__(self):
        return len(self.frames) // self.step

    def __getitem__(self, index):
        frames = self.frames[index * self.step:(index + 1) * self.step]
        groups = []
        for view, paths in self.paths.items():
            for frame in frames:
                rows = self.boxes[view].get(frame, [])
                if not rows or frame not in paths:
                    continue
                image = cv2.imdecode(np.fromfile(paths[frame], dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Unreadable image {paths[frame]}")
                height, width = image.shape[:2]
                crops, boxes = [], []
                for row in rows:
                    _, x, y, w, h, *_ = row
                    left, top = max(int(x), 0), max(int(y), 0)
                    right, bottom = min(int(x + w), width), min(int(y + h), height)
                    if right <= left or bottom <= top:
                        continue
                    crop = cv2.resize(image[top:bottom, left:right], (224, 224))
                    crops.append(crop[:, :, ::-1].transpose(2, 0, 1))
                    boxes.append(row[1:5])
                if crops:
                    groups.append((view, boxes, np.stack(crops)))
        return frames[0], groups


def normalize(crops, device, mean, std):
    images = torch.as_tensor(np.concatenate(crops), device=device).float().div_(255)
    return (images - mean) / std

