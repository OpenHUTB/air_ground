"""Evaluate the association review control with FC or CVSR input scores."""

from unittest.mock import patch

import torch

from ag_star.evaluation import association
from ag_star.evaluation.scoring import frame_features


METHOD = "Association-Review"


def evaluate(model, head, testing, norms, device, directory):
    prepared = {}
    matched = {}
    global_descriptors = association.global_descriptors

    def descriptors(model, groups, norms, device):
        if head is None:
            return global_descriptors(model, groups, norms, device)
        crops, cls = frame_features(model, groups, norms, device, trees=False)
        prepared.clear()
        prepared.update({camera: head.prepare(crop) for camera, crop in crops.items()})
        return torch.from_numpy(cls)

    class ReviewReader(association.FrameReader):
        def capture(self, module, inputs, output):
            super().capture(module, inputs, output)
            if head is not None:
                for (left, right), raw in self.blocks.items():
                    if raw.size:
                        i, j = ([int(det.id) for det in self.locals[view].detections] for view in (left, right))
                        base = torch.as_tensor(raw, device=device)
                        scores = head(base, prepared[left].subset(i), prepared[right].subset(j))[0]
                        self.blocks[left, right] = scores.detach().cpu().numpy()

        def read(self, frame, boxes, vectors):
            display, groups, blocks = super().read(frame, boxes, vectors)
            matched.clear()
            matched.update(self.matched_features(groups))
            return display, groups, blocks

    class ReviewEngine(association.OCSAAssociator):
        def __init__(self, level, config):
            super().__init__(7, config, corrections=("override",),
                             override_policy="review", tracklet_review=True)

        def step(self, *args):
            return super().step(*args, features=matched)

    # The existing scorer writes the same predictions and metrics used in the archive.
    with patch.multiple(association, FrameReader=ReviewReader, global_descriptors=descriptors,
                        OCSAAssociator=ReviewEngine):
        return association.evaluate_association(model, testing, norms, device, directory, report_name="review")
