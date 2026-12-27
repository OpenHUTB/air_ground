"""Adapt per-crop evidence to the post-NMS ordering of the Lite tracker."""
import numpy as np
import torch
from association.matrix import assignment


def temporal_links(current, previous):
    """Mutual IoU maxima over consecutive detections, independent of cross-view scores."""
    x = current[:,None,:]
    y = previous[None,:,:]
    wh = (torch.minimum(x[...,:2]+x[...,2:],y[...,:2]+y[...,2:]) -
          torch.maximum(x[...,:2],y[...,:2])).clamp_min(0)
    inter = wh.prod(-1)
    iou = inter / (x[...,2:].prod(-1)+y[...,2:].prod(-1)-inter).clamp_min(1e-8)
    best = iou.max(1)
    valid = (best.values >= .5) & (iou.argmax(0)[best.indices] == torch.arange(len(current),device=x.device))
    return best.indices, valid


class FrameCalibration:
    def __init__(self, head, confirm=False, paired_diagnostics=False):
        self.head = head
        self.confirm = confirm
        self.paired_diagnostics = paired_diagnostics
        self.previous = None
        self.last = None

    def bind(self, evidence):
        self.evidence = evidence
        self.last = None
        self.raw_scores = None

    def __call__(self, frame, base, detections):
        order = [[int(d.id) for d in ds] for ds in detections]
        score = base
        reliability = None
        if self.evidence is not None:
            a,b = [e[idx] for e,idx in zip(self.evidence,order)]
            score = self.head(base,a,b)
            if not self.paired_diagnostics:
                reliability = (a[:,None,409:] * b[None,:,409:]).mean(-1)
        if self.paired_diagnostics:
            self.raw_scores = base.detach().cpu().numpy()
        self.last = (order, score.detach().cpu().numpy(),
                     None if reliability is None else reliability.cpu().numpy())
        if self.confirm:
            boxes = [torch.as_tensor(np.stack([d.tlwh for d in ds]), device=score.device) for ds in detections]
            agreed = torch.zeros_like(score, dtype=torch.bool)
            if self.previous is not None and frame == self.previous[0]+1:
                _, prev, decisions = self.previous
                i,vi = temporal_links(boxes[0], prev[0])
                j,vj = temporal_links(boxes[1], prev[1])
                agreed = vi[:,None] & vj[None,:] & decisions[i[:,None],j[None,:]]
            self.previous = frame, boxes, assignment(score,.5).to(score.device).bool()
            # A moderate association needs independent temporal correspondence in both views.
            score = torch.where((score < .70) & ~agreed, 0., score)
        return score

