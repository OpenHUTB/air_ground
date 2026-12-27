"""Four-neighbor agglomeration and legal budgeted cuts over the entire crop."""
from functools import lru_cache
from heapq import heapify, heappop, heappush

import numpy as np
import torch
from torch.nn import functional as F

LEAVES = 196
ROOT = 2 * LEAVES - 2
MIN_REGIONS, MAX_REGIONS = 2, 12
RULE_THRESHOLD = 0.80


@lru_cache(maxsize=1)
def grid():
    cells = np.indices((14, 14)).reshape(2, -1).T
    edges = [(i, i + 1) for i in range(LEAVES) if i % 14 != 13]
    edges += [(i, i + 14) for i in range(LEAVES - 14)]
    return cells, edges


def build_tree(tokens):
    """Pool unit-normalized patch tokens before regional projection."""
    cells, edges = grid()
    values = np.empty((ROOT + 1, tokens.shape[-1]), dtype=np.float32)
    values[:LEAVES] = tokens
    sums = np.empty_like(values)
    sums[:LEAVES] = tokens
    sizes = np.ones(ROOT + 1, dtype=np.int32)
    centers = np.zeros((ROOT + 1, 2), dtype=np.float32)
    centers[:LEAVES] = cells / 13
    quality = np.ones(ROOT + 1, dtype=np.float32)
    affinity = np.ones(ROOT + 1, dtype=np.float32)
    children = np.full((ROOT + 1, 2), -1, dtype=np.int16)
    neighbors = [set() for _ in range(ROOT + 1)]
    first, second = np.asarray(edges).T
    initial = np.einsum("ij,ij->i", tokens[first], tokens[second])
    queue = [(-float(sim), a, b) for (a, b), sim in zip(edges, initial)]
    heapify(queue)
    active = set(range(LEAVES))
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    for parent in range(LEAVES, ROOT + 1):
        while True:
            score, a, b = heappop(queue)
            if a in active and b in active:
                break
        children[parent] = (a, b)
        affinity[parent] = -score
        active.remove(a)
        active.remove(b)
        active.add(parent)
        sizes[parent] = sizes[a] + sizes[b]
        sums[parent] = sums[a] + sums[b]
        pooled = sums[parent] / sizes[parent]
        norm = np.linalg.norm(pooled)
        quality[parent] = norm
        values[parent] = pooled / max(float(norm), 1e-12)
        centers[parent] = (sizes[a] * centers[a] + sizes[b] * centers[b]) / sizes[parent]
        neighbors[parent] = (neighbors[a] | neighbors[b]) - {a, b}
        adjacent = sorted(neighbors[parent])
        similarities = np.einsum("ij,j->i", values[adjacent], values[parent])
        for node, sim in zip(adjacent, similarities):
            neighbors[node].discard(a)
            neighbors[node].discard(b)
            neighbors[node].add(parent)
            heappush(queue, (-float(sim), node, parent))
    depths = np.zeros(ROOT + 1, dtype=np.int16)
    for parent in range(ROOT, LEAVES - 1, -1):
        depths[children[parent]] = depths[parent] + 1
    left, right = children[LEAVES:].T
    meta = np.stack((
        affinity[LEAVES:],
        np.minimum(sizes[left], sizes[right]) / LEAVES,
        np.maximum(sizes[left], sizes[right]) / LEAVES,
        np.minimum(sizes[left], sizes[right]) / np.maximum(sizes[left], sizes[right]),
        np.linalg.norm(centers[left] - centers[right], axis=-1) / np.sqrt(2),
        np.minimum(quality[left], quality[right]),
        np.maximum(quality[left], quality[right]),
        quality[LEAVES:],
        depths[LEAVES:] / (MAX_REGIONS - 1),
    ), axis=-1).astype(np.float32)
    return children, sizes, depths, meta, sums / sizes.astype(np.float32)[:, None]


def pack_trees(tokens, projection):
    if tokens.shape[1:] != (LEAVES, projection.shape[0]):
        raise ValueError(f"Expected 196 patches matching the projection width, got {tokens.shape}")
    parts = list(zip(*(build_tree(sample.numpy()) for sample in tokens.cpu().contiguous())))
    children, sizes, depths, meta, pooled = [torch.from_numpy(np.stack(part)) for part in parts]
    pooled = F.normalize(pooled.to(projection.device) @ projection, dim=-1).half().cpu()
    return children, sizes, depths, meta, pooled


def cut(children, preference, *, threshold, minimum=MIN_REGIONS, maximum=MAX_REGIONS):
    """Smaller preference means stronger evidence for splitting the node."""
    frontier = [ROOT]
    while len(frontier) < maximum:
        candidates = [node for node in frontier if node >= LEAVES]
        if not candidates:
            break
        index = min(candidates, key=lambda node: (preference[node - LEAVES], node))
        if len(frontier) >= minimum and preference[index - LEAVES] >= threshold:
            break
        frontier.remove(index)
        frontier.extend(map(int, children[index]))
    return sorted(frontier)


def support(children, node):
    if node < LEAVES:
        return [node]
    a, b = children[node]
    return support(children, int(a)) + support(children, int(b))


def alternatives(children, preference, hard):
    """Bound the soft tree per crop while keeping its hard-cut alternatives."""
    hard = set(hard)
    split = set()
    nodes = [ROOT]
    while nodes:
        node = nodes.pop()
        if node not in hard:
            split.add(node)
            nodes.extend(map(int, children[node]))
    frontier = set(hard)
    # At most 35 nodes in the differentiable proxy. The hard cut uses the full tree.
    while len(split) < 17:
        possible = [n for n in frontier if n >= LEAVES]
        if not possible:
            break
        node = min(possible, key=lambda n: (abs(preference[n - LEAVES]), n))
        split.add(node)
        frontier.remove(node)
        frontier.update(map(int, children[node]))
    return split


def selection_mass(children, logits, split):
    # Splitting the root is mandatory under the two-region minimum.
    selected, mass = [], []
    todo = [(ROOT, logits.new_ones(()))]
    while todo:
        node, reach = todo.pop()
        if node not in split:
            selected.append(node)
            mass.append(reach)
            continue
        if node != ROOT:
            merge = logits[node - LEAVES].sigmoid()
            selected.append(node)
            mass.append(reach * merge)
            reach = reach * (1 - merge)
        todo.extend((int(child), reach) for child in children[node])
    return selected, torch.stack(mass)
