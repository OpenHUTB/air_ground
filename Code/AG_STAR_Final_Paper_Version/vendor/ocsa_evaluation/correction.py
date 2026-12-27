"""Independent spatial checks and recent identity memory for online corrections."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReleasedIdentity:
    detached: tuple
    retained_id: int
    detached_id: int
    frame: int


def layout_errors(source, target, anchor, alternatives):
    """Predict horizontal position from independent, leave-one-out checked anchors."""
    if len(source) < 4:
        return None
    source, target = np.asarray(source), np.asarray(target)[:, 0]
    if not all(np.isfinite(points).all() for points in (source, target, anchor, alternatives)):
        return None
    spread = np.ptp(source, axis=0)
    if min(spread) < 0.06 or np.ptp(target) < 0.12:
        return None
    low, high = source.min(axis=0), source.max(axis=0)
    if np.any(anchor < low - 0.1 * spread) or np.any(anchor > high + 0.1 * spread):
        return None
    design = np.column_stack(((source - low) / spread, np.ones(len(source))))
    if np.linalg.cond(design) > 12:
        return None
    fit, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    residuals = []
    for i in range(len(source)):
        use = np.arange(len(source)) != i
        held_out, _, rank, _ = np.linalg.lstsq(design[use], target[use], rcond=None)
        if rank != 3:
            return None
        residuals.append(abs(design[i] @ held_out - target[i]))
    error = float(np.median(residuals))
    if error > 0.04 or max(residuals) > 0.08:
        return None
    predicted = np.r_[((anchor - low) / spread), 1] @ fit
    return tuple(abs(point[0] - predicted) for point in alternatives), max(0.03, 2 * error)
