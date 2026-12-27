"""MvMHAT++ temperature blocks and thresholded Hungarian decisions."""
import math

import torch
from torch.nn import functional as F

import config as C
from Tools.linear_assignment import sklearn_linear_assignment


def affinity(features, sizes):
    if not sizes or any(size < 1 for size in sizes) or sum(sizes) != len(features):
        raise ValueError("Block sizes must cover all features with nonempty groups")
    normalized = F.normalize(features, dim=-1)
    similarity = normalized @ normalized.T
    blocks = [[F.softmax(block * (math.log(C.delta / (1 - C.delta) * size) / C.epsilon), dim=1)
               for block, size in zip(row.split(sizes, dim=1), sizes)]
              for row in similarity.split(sizes, dim=0)]
    return similarity, blocks, join_blocks(blocks)


def join_blocks(blocks):
    return torch.cat([torch.cat(row, dim=1) for row in blocks], dim=0)


def assignment(scores, threshold):
    matrix = scores.detach().cpu().numpy()
    matrix = (matrix >= threshold) * matrix
    result = torch.zeros(scores.shape, dtype=scores.dtype)
    for i, j in sklearn_linear_assignment(-matrix):
        if matrix[i, j] != 0:
            result[i, j] = 1
    return result
