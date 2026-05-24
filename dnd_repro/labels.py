from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np

from .metrics import lscc_size


def greedy_labels(graph: nx.DiGraph, threshold: float = 0.1) -> np.ndarray:
    nodes = list(graph.nodes())
    labels = np.zeros(len(nodes), dtype=np.float32)
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    work = graph.copy()
    original_n = max(graph.number_of_nodes(), 1)
    target = threshold * original_n

    while work.number_of_nodes() and lscc_size(work) > target:
        base = lscc_size(work)
        best_node = None
        best_score = (-1, -1)
        for node in list(work.nodes()):
            candidate = work.copy()
            candidate.remove_node(node)
            new_size = lscc_size(candidate)
            score = (base - new_size, work.in_degree(node) + work.out_degree(node))
            if score > best_score:
                best_node = node
                best_score = score
        if best_node is None:
            break
        labels[node_to_idx[best_node]] = 1.0
        work.remove_node(best_node)
    return labels


def exact_fractional_labels(graph: nx.DiGraph, threshold: float = 0.1, max_n: int = 14) -> np.ndarray:
    nodes = list(graph.nodes())
    if len(nodes) > max_n:
        raise ValueError(f"Exact labels are intended for n <= {max_n}, got {len(nodes)}")
    original_n = max(graph.number_of_nodes(), 1)
    target = threshold * original_n
    labels = np.zeros(len(nodes), dtype=np.float32)
    if lscc_size(graph) <= target:
        return labels

    optimal_sets: list[tuple[int, ...]] = []
    for r in range(1, len(nodes) + 1):
        for combo in combinations(nodes, r):
            candidate = graph.copy()
            candidate.remove_nodes_from(combo)
            if lscc_size(candidate) <= target:
                optimal_sets.append(combo)
        if optimal_sets:
            break

    if not optimal_sets:
        return labels
    counts = {node: 0 for node in nodes}
    for combo in optimal_sets:
        for node in combo:
            counts[node] += 1
    denom = float(len(optimal_sets))
    return np.asarray([counts[node] / denom for node in nodes], dtype=np.float32)
