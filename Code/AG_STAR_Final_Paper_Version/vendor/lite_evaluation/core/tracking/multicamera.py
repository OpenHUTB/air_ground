"""Adapt dynamic synchronized detections to the official shared-ID DeepSORT."""
import numpy as np

from deep_sort.mvtracker import MVTracker
from deep_sort.update import Update


class MultiCameraTracker:
    def __init__(self, cameras, stan, dim, device):
        self.cameras = tuple(cameras)
        if len(self.cameras) < 2 or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("Expected at least two unique cameras")
        self.dim = dim
        self.empty = np.empty((0, 10 + dim))
        self.updater = Update({camera: {"detections": self.empty} for camera in self.cameras},
                              MVTracker(list(self.cameras)), False, model=stan)
        self.updater.device = device
        self.updater.feature_dim = dim
        self.last_frame = None

    def step(self, frame, boxes_by_camera, features):
        expected = sum(len(boxes_by_camera.get(camera, [])) for camera in self.cameras)
        if features.shape != (expected, self.dim):
            raise ValueError("Feature rows must follow all camera detection boxes")
        if self.last_frame is not None and frame <= self.last_frame:
            raise ValueError("Expected chronological tracking windows")
        if self.last_frame is not None:
            for missing in range(self.last_frame + 1, frame):
                self._update(missing, {}, self.empty[:, 10:])
        self.last_frame = frame
        return self._update(frame, boxes_by_camera, features)

    def _update(self, frame, boxes_by_camera, features):
        offset = 0
        for camera in self.cameras:
            boxes = boxes_by_camera.get(camera, [])
            meta = [[frame, index, *box, 1, 0, 0, 0] for index, box in enumerate(boxes)]
            end = offset + len(boxes)
            self.updater.seq[camera]["detections"] = (
                np.column_stack((meta, features[offset:end])) if len(boxes) else self.empty)
            offset = end
        self.updater.frame_matching(frame)
        self.updater.frame_callback(frame)
        rows = {}
        for camera in self.cameras:
            self.updater.frame_display(None, frame, camera)
            rows[camera] = self.updater.result[camera][:]
            self.updater.result[camera].clear()
            if len({row[1] for row in rows[camera]}) != len(rows[camera]):
                raise RuntimeError(f"Duplicate track IDs in camera {camera}, frame {frame}")
        return rows
