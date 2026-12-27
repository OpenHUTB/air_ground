"""CVSR scoring heads for baseline candidates."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from vendor.cseac_v2 import CalibratorV2, MAX_LOGIT_CORRECTION, _projection, fixed_evidence
from ag_star.models.matching import hard_stats, paired_soft_stats
from ag_star.models.regions import (LEAVES, MAX_REGIONS, RULE_THRESHOLD, alternatives, cut,
                      pack_trees, selection_mass)

VARIANTS = ("CVSR", "CVSR-no-center", "Adaptive-Rule", "Adaptive-Selector", "Adaptive-Gain", "Adaptive-Gain-Center")
CENTERLESS_COLUMNS = (0, 2, 3, 4, 5, 7)
LOCAL_WIDTH = 5 * 120


def globals_of(fixed):
    return fixed[:, :-(LOCAL_WIDTH + 2)]


@torch.no_grad()
def encode(model, images, heights, norms, trees, chunk=32, *, defer_trees=False):
    evidence, patch_batches = [], []
    mean, std = norms
    for rgb, size in zip(images.split(chunk), heights.split(chunk)):
        cls, patches = model.token_features((rgb - mean) / std)
        cls = F.normalize(cls.float(), dim=-1)
        patches = F.normalize(patches.float(), dim=-1)
        fixed = fixed_evidence(cls, patches, rgb, size)
        evidence.append(fixed.cpu())
        if trees:
            patch_batches.append(patches.cpu())
    fixed = torch.cat(evidence)
    if not trees:
        return fixed, ()
    if defer_trees:
        return fixed, patch_batches
    return fixed, encode_trees(patch_batches, images.device)


def encode_trees(patch_batches, device):
    projection = _projection(device, torch.float32, patch_batches[0].shape[-1])
    return tuple(torch.cat(parts) for parts in zip(*(pack_trees(x, projection) for x in patch_batches)))


class RegionSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(120, 32)
        self.mlp = nn.Sequential(nn.Linear(73, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, pooled, children, meta):
        low = self.project(pooled)
        row = torch.arange(len(low), device=low.device)[:, None, None]
        left, right = low[row, children[:, LEAVES:].long()].unbind(2)
        combined = torch.cat(((left - right).abs(), left * right, meta), -1)
        return self.mlp(combined).squeeze(-1)


def padded_indices(cuts, width):
    return torch.tensor([nodes + [0] * (width - len(nodes)) for nodes in cuts]), torch.tensor(list(map(len, cuts)))


@dataclass
class Prepared:
    fixed: torch.Tensor
    regions: torch.Tensor
    valid: torch.Tensor
    cuts: list
    logits: torch.Tensor = None
    soft_regions: torch.Tensor = None
    mass: torch.Tensor = None

    def subset(self, indices):
        return Prepared(self.fixed[indices], self.regions[indices], self.valid[indices],
                        [self.cuts[i] for i in indices])


class Head(nn.Module):
    def __init__(self, version):
        super().__init__()
        self.version = version
        self.adaptive = version.startswith("Adaptive-")
        self.center = version in ("CVSR", "Adaptive-Gain-Center")
        baseline = CalibratorV2(competition=False)
        self.patch_adapter = baseline.patch_adapter
        self.scorer = baseline.scorer
        if not self.center:
            first = nn.Linear(6, 32)
            with torch.no_grad():
                first.weight.copy_(baseline.scorer[0].weight[:, CENTERLESS_COLUMNS])
                first.bias.copy_(baseline.scorer[0].bias)
            self.scorer[0] = first
        self.selector = RegionSelector() if version in ("Adaptive-Selector", "Adaptive-Gain", "Adaptive-Gain-Center") else None

    def adapted(self, value):
        return F.normalize(value + self.patch_adapter(value), dim=-1)

    def prepare(self, crop, *, soft=False, fixed_count=None):
        device = self.scorer[0].weight.device
        fixed, hierarchy = crop
        fixed = fixed.to(device)
        if not self.adaptive:
            parts = self.adapted(fixed[:, -(4 * 120 + 2):-2].reshape(-1, 4, 120))
            valid = torch.ones(parts.shape[:2], device=device, dtype=torch.bool)
            return Prepared(fixed, parts, valid, [[0, 1, 2, 3] for _ in fixed])
        children, _, _, metadata, encoded = hierarchy
        encoded = encoded.to(device, dtype=torch.float32)
        logits = self.selector(encoded, children.to(device), metadata.to(device)) if self.selector is not None else None
        preferences = (logits.detach().cpu() if logits is not None else metadata[:, :, 0]).numpy()
        threshold = 0 if logits is not None else RULE_THRESHOLD
        trees = children.numpy()
        budget = {} if fixed_count is None else {"minimum": fixed_count, "maximum": fixed_count}
        cuts = [cut(tree, pref, threshold=threshold, **budget) for tree, pref in zip(trees, preferences)]
        ids, counts = padded_indices(cuts, MAX_REGIONS)
        row = torch.arange(len(encoded), device=device)[:, None]
        valid = torch.arange(MAX_REGIONS, device=device) < counts[:, None].to(device)
        out = Prepared(fixed, self.adapted(encoded[row, ids.to(device)]), valid, cuts, logits)
        if soft and logits is not None:
            candidates, weights = zip(*(
                selection_mass(tree, logit, alternatives(tree, pref, hard))
                for tree, pref, hard, logit in zip(trees, preferences, cuts, logits)
            ))
            indices, _ = padded_indices(candidates, max(map(len, candidates)))
            out.mass = nn.utils.rnn.pad_sequence(weights, batch_first=True)
            # The adapter uses hard-selected regions for its gradient. The surrogate
            # sends only the selector the alternative-region gradient.
            with torch.no_grad():
                out.soft_regions = self.adapted(encoded[row, indices.to(device)])
        return out

    def forward(self, base, left, right, supervised=None):
        stats = hard_stats(left.regions, right.regions, left.valid, right.valid)
        if supervised is not None and left.mass is not None:
            rows, cols = supervised
            # Only the candidates used by the original identity loss need a proxy.
            proxy = torch.cat([
                paired_soft_stats(left.soft_regions[i], right.soft_regions[j], left.mass[i], right.mass[j])
                for i, j in zip(rows.split(64), cols.split(64))
            ])
            indices = rows * base.shape[1] + cols
            stats = stats.flatten(0, 1).index_add(0, indices, proxy - proxy.detach()).view_as(stats)

        a, b = left.fixed, right.fixed
        raw = torch.logit(base.float().clamp(1e-5, 1 - 1e-5))
        cls = globals_of(a) @ globals_of(b).T
        availability = torch.minimum(a[:, -2, None], b[None, :, -2]).clamp(0, 1)
        local, weak, mean = stats.unbind(-1)
        if self.center:
            center_start = -(LOCAL_WIDTH + 2)
            center_end = center_start + 120
            center = self.adapted(a[:, center_start:center_end]) @ self.adapted(b[:, center_start:center_end]).T
            texture = torch.minimum(a[:, -1, None], b[None, :, -1]).clamp(0, 1)
            cues = (cls, center, local, weak, mean, availability, texture, raw / 5)
        else:
            cues = (cls, local, weak, mean, availability, raw / 5)
        shift = self.scorer(torch.stack(cues, -1)).squeeze(-1)
        limit = MAX_LOGIT_CORRECTION
        correction = limit * availability.sqrt() * (shift / limit).tanh()
        logits = raw + correction
        score = (base + (logits.sigmoid() - raw.sigmoid())).clamp(0, 1)
        return score, logits, correction, stats


def initialized_head(version, seed):
    # A single CPU seed determines both the common scorer columns and selector.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Head(version)
