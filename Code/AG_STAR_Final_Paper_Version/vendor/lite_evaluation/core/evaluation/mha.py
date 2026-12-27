"""Python port of evaluation_MHA.m and hor_match_box.m."""
from itertools import combinations
import numpy as np

def annotated_iou(a, b):
    """Bundled get_IOU.m uses inclusive pixel bounds (+1)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    left = np.maximum(a[:, None, 2:4], b[None, :, 2:4])
    right = np.minimum(a[:, None, 2:4] + a[:, None, 4:6],
                       b[None, :, 2:4] + b[None, :, 4:6])
    intersection = np.maximum(right - left + 1, 0).prod(axis=2)
    area_a = (a[:, 4:6] + 1).prod(axis=1)
    area_b = (b[:, 4:6] + 1).prod(axis=1)
    return intersection / (area_a[:, None] + area_b[None, :] - intersection)


def map_prediction_ids(gt, pred):
    iou = annotated_iou(gt, pred)
    matches = np.zeros(iou.shape, dtype=bool)
    mapped = np.zeros(len(gt))
    if len(gt) and len(pred):
        cols = iou.argmax(axis=1)
        rows = iou.argmax(axis=0)
        for r, c in enumerate(cols):
            matches[r, c] = iou[r, c] > .5
        for c, r in enumerate(rows):
            matches[r, c] |= iou[r, c] > .5
        # MATLAB find traverses columns first; repeated GT assignments retain last.
        for c in range(len(pred)):
            for r in np.flatnonzero(matches[:, c]):
                mapped[r] = pred[c, 1]
    return mapped


def transform(a, b):
    inter, ia, ib = np.intersect1d(a, b, return_indices=True)
    ta, tb = np.zeros(len(a)), np.zeros(len(b))
    ta[ia], tb[ib] = a[ia], b[ib]
    return inter, ta, tb


def cross_frame(views):
    tp = recall_den = precision_den = missed = fp = mismatch = boxes = 0
    for (ga, pa), (gb, pb) in combinations(views, 2):
        if not len(gb):
            precision_den += len(pb)
            continue
        if not len(ga):
            precision_den += len(pa)
            continue
        ma, mb = map_prediction_ids(ga, pa), map_prediction_ids(gb, pb)
        fp += len(np.intersect1d(np.setdiff1d(pa[:, 1], ma), pb[:, 1]))
        fp += len(np.intersect1d(np.setdiff1d(pb[:, 1], mb), pa[:, 1]))
        ginter, gta, gtb = transform(ga[:, 1], gb[:, 1])
        pinter, pta, ptb = transform(ma, mb)
        ai = np.flatnonzero((gta != 0) & (pta != 0))
        bi = np.flatnonzero((gtb != 0) & (ptb != 0))
        _, ia, ib = np.intersect1d(gta[ai], gtb[bi], return_indices=True)
        right = np.sum((gta[ai][ia] - pta[ai][ia]) ==
                       (gtb[bi][ib] - ptb[bi][ib]))
        tp += int(right)
        missed += (len(ginter) - len(pinter)) * 2
        mismatch += len(pinter) - int(right)
        boxes += len(ga) + len(gb)
        recall_den += np.sum(gta > 0)
        precision_den += np.sum(pta > 0)
    return (tp / precision_den if precision_den else 0,
            tp / recall_den if recall_den else 0, missed, fp, mismatch, boxes)


