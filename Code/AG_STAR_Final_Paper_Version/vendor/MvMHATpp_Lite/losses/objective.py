"""Official consistency, pseudo-label and matrix constraint objectives."""
import torch

import config as C
from association.matrix import affinity, assignment, join_blocks
from losses.official import (nuclear_norm, one_pred_row_col_loss, pairwise_loss_consider_zero_case,
                             symmetry_loss, triplewise_loss_consider_zero_case, weighted_binary_focal_entropy)


def objective(model, features, sizes):
    _, blocks, matrix = affinity(features, sizes)
    scores = model.stan(matrix.unsqueeze(0))[0].clamp(.0001, .9999)
    with torch.no_grad():
        labels = join_blocks([[assignment(block, .5) for block in row] for row in blocks]).to(scores)
    loss = C.pseduo_label_weight * weighted_binary_focal_entropy(scores, labels)
    loss = loss + C.pairwise_loss_weight * pairwise_loss_consider_zero_case(blocks)
    if len(sizes) > 2:
        loss = loss + C.triplewise_loss_weight * triplewise_loss_consider_zero_case(blocks)
    return (loss + C.symmetry_loss * symmetry_loss(scores) + C.nuclear_norm * nuclear_norm(scores)
            + C.sum_loss * one_pred_row_col_loss(scores, len(sizes)))
