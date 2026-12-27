"""Frame-level STAN-FC calibration from frozen ViT crop evidence."""

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


VIT_WIDTH = 384
PATCH_WIDTH = 120
PATCH_GROUPS = 5
MAX_LOGIT_CORRECTION = 5.0


@lru_cache(maxsize=8)
def _projection(device, dtype, width=VIT_WIDTH):
    """A fixed projection keeps cached regional evidence from dominating storage."""
    generator = torch.Generator(device="cpu").manual_seed(1109)
    matrix = torch.randn(width, PATCH_WIDTH, generator=generator, dtype=torch.float32)
    return F.normalize(matrix, dim=0).to(device=device, dtype=dtype)


def extract(vit, rgb, heights, mean, std):
    """Return the original CLS and compact evidence with the same crop order."""
    tokens = vit.forward_features((rgb - mean) / std)
    cls = F.normalize(tokens[:, 0], dim=-1)
    patches = F.normalize(tokens[:, 1:], dim=-1)
    return cls, fixed_evidence(cls, patches, rgb, heights)


def fixed_evidence(cls, patches, rgb, heights):
    patches = patches.reshape(len(rgb), 14, 14, -1)
    regions = [patches[:, 4:10, 4:10].mean((1, 2))]
    regions.extend(
        patches[:, rows, cols].mean((1, 2))
        for rows in (slice(1, 8), slice(6, 13))
        for cols in (slice(1, 8), slice(6, 13))
    )
    pooled = torch.stack(regions, dim=1)
    pooled = F.normalize(pooled @ _projection(patches.device, patches.dtype, patches.shape[-1]), dim=-1)

    luminance = rgb.mean(dim=1)
    h, w = rgb.shape[-2:]
    center = luminance[:, round(h * 2 / 7):round(h * 5 / 7), round(w * 2 / 7):round(w * 5 / 7)]
    texture = (center.flatten(1).std(dim=1, unbiased=False) / 0.18).clamp(0, 1)
    scale = (heights / 64).clamp(0, 1)
    return torch.cat((cls, pooled.flatten(1), scale[:, None], texture[:, None]), dim=1)


def intervene(rgb):
    """Feather all four edges towards their mean colour while preserving the center."""
    h, w = rgb.shape[-2:]
    rows = torch.linspace(-1, 1, h, dtype=rgb.dtype, device=rgb.device).abs()
    cols = torch.linspace(-1, 1, w, dtype=rgb.dtype, device=rgb.device).abs()
    radius = torch.maximum(rows[:, None], cols[None, :])
    alpha = ((radius - 0.5) * 2).clamp(0, 1).square()[None, None]
    edge_mean = (rgb * alpha).sum((-2, -1), keepdim=True) / alpha.sum().clamp_min(1)
    return torch.lerp(rgb, edge_mean, alpha * 0.65)


def _strongest_rival_margin(scores):
    """Compare each edge with its best row rival, excluding the edge itself."""
    if scores.shape[1] < 2:
        return torch.zeros_like(scores)
    top = scores.topk(2, dim=1)
    cols = torch.arange(scores.shape[1], device=scores.device)
    rival = torch.where(cols == top.indices[:, :1], top.values[:, 1:], top.values[:, :1])
    return scores - rival


class CalibratorV2(nn.Module):
    """Use symmetric local appearance comparisons to correct a STAN logit."""

    def __init__(self, competition=True):
        super().__init__()
        self.competition = competition
        self.patch_adapter = nn.Sequential(
            nn.Linear(PATCH_WIDTH, 32, bias=False),
            nn.GELU(),
            nn.Linear(32, PATCH_WIDTH, bias=False),
        )
        self.scorer = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
        self.competitor = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.patch_adapter[-1].weight)
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)
        nn.init.zeros_(self.competitor.weight)

    def _regions(self, evidence):
        regions = evidence[:, VIT_WIDTH:-2].reshape(-1, PATCH_GROUPS, PATCH_WIDTH)
        return F.normalize(regions + self.patch_adapter(regions), dim=-1)

    def forward(self, base, left, right, return_aux=False):
        base = base.float()
        base_logits = torch.logit(base.clamp(1e-5, 1 - 1e-5))
        cls = left[:, :VIT_WIDTH] @ right[:, :VIT_WIDTH].T
        a, b = self._regions(left), self._regions(right)

        center = a[:, 0] @ b[:, 0].T
        quadrants = torch.einsum("npd,mqd->nmpq", a[:, 1:], b[:, 1:])
        # Each quadrant can match any quadrant across views.
        row_match = quadrants.amax(dim=-1)
        col_match = quadrants.amax(dim=-2)
        local = (row_match.mean(-1) + col_match.mean(-1)) / 2
        weak_local = torch.minimum(row_match.amin(-1), col_match.amin(-1))
        patch_average = quadrants.mean((-2, -1))

        availability = torch.minimum(left[:, -2, None], right[None, :, -2]).clamp(0, 1)
        texture = torch.minimum(left[:, -1, None], right[None, :, -1]).clamp(0, 1)
        pair_features = torch.stack(
            (cls, center, local, weak_local, patch_average, availability, texture, base_logits / 5),
            dim=-1,
        )
        shift = self.scorer(pair_features).squeeze(-1)
        if self.competition:
            appearance = (cls + center + local) / 3
            row_margin = _strongest_rival_margin(appearance)
            col_margin = _strongest_rival_margin(appearance.T).T
            margins = torch.stack(
                ((row_margin + col_margin) / 2, torch.minimum(row_margin, col_margin)), dim=-1,
            )
            shift = shift + self.competitor(margins).squeeze(-1)
        correction = MAX_LOGIT_CORRECTION * availability.sqrt() * (shift / MAX_LOGIT_CORRECTION).tanh()
        logits = base_logits + correction
        # The subtraction preserves the original probability exactly at zero correction,
        # including endpoints that are clipped only for the logit calculation.
        score = (base + (logits.sigmoid() - base_logits.sigmoid())).clamp(0, 1)
        if return_aux:
            return score, logits, correction
        return score
