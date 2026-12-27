"""Original symmetric local statistics on padded, variable-size regions."""
import torch


def hard_stats(left, right, left_ok, right_ok):
    sim = torch.einsum("nkd,mld->nmkl", left, right)
    valid = left_ok[:, None, :, None] & right_ok[None, :, None, :]
    sim_max = sim.masked_fill(~valid, -torch.inf)
    row, col = sim_max.amax(-1), sim_max.amax(-2)
    row_ok, col_ok = left_ok[:, None, :], right_ok[None, :, :]
    left_count, right_count = row_ok.sum(-1), col_ok.sum(-1)
    local = (row.masked_fill(~row_ok, 0).sum(-1) / left_count +
             col.masked_fill(~col_ok, 0).sum(-1) / right_count) / 2
    weakest = torch.minimum(row.masked_fill(~row_ok, torch.inf).amin(-1),
                            col.masked_fill(~col_ok, torch.inf).amin(-1))
    mean = sim.masked_fill(~valid, 0).sum((-2, -1)) / (left_count * right_count)
    return torch.stack((local, weakest, mean), dim=-1)


def paired_soft_stats(left, right, left_mass, right_mass, temperature=0.12):
    similarity = torch.bmm(left, right.transpose(1, 2))
    a = left_mass / left_mass.sum(-1, keepdim=True)
    b = right_mass / right_mass.sum(-1, keepdim=True)
    log_a = a.clamp_min(1e-12).log()
    log_b = b.clamp_min(1e-12).log()
    row = temperature * torch.logsumexp(similarity / temperature + log_b[:, None, :], dim=-1)
    col = temperature * torch.logsumexp(similarity / temperature + log_a[:, :, None], dim=-2)
    best = ((row * a).sum(-1) + (col * b).sum(-1)) / 2
    weak_a = -temperature * torch.logsumexp(-row / temperature + log_a, dim=-1)
    weak_b = -temperature * torch.logsumexp(-col / temperature + log_b, dim=-1)
    weak = torch.minimum(weak_a, weak_b)
    mean = torch.einsum("bk,bkl,bl->b", a, similarity, b)
    return torch.stack((best, weak, mean), dim=-1)
