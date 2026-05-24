from __future__ import annotations

import networkx as nx
import numpy as np


FEATURE_NAMES = ("in_degree", "out_degree", "total_degree", "pagerank", "betweenness")


def _safe_max(values: np.ndarray) -> float:
    max_value = float(np.max(values)) if values.size else 0.0
    return max_value if max_value > 0 else 1.0


def node_feature_matrix(
    graph: nx.DiGraph,
    betweenness_k: int | None = None,
    seed: int = 0,
    pagerank_feature: bool = True,
) -> np.ndarray:
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)

    in_deg = np.asarray([graph.in_degree(v) for v in nodes], dtype=np.float32)
    out_deg = np.asarray([graph.out_degree(v) for v in nodes], dtype=np.float32)
    total_deg = in_deg + out_deg
    in_deg = in_deg / _safe_max(in_deg)
    out_deg = out_deg / _safe_max(out_deg)
    total_deg = total_deg / _safe_max(total_deg)

    if pagerank_feature:
        try:
            pagerank = nx.pagerank(graph, max_iter=100, tol=1e-6)
        except nx.PowerIterationFailedConvergence:
            pagerank = {v: 1.0 / n for v in nodes}
        pr = np.asarray([pagerank.get(v, 0.0) for v in nodes], dtype=np.float32)
    else:
        pr = np.zeros(n, dtype=np.float32)
    pr = pr / _safe_max(pr)

    if betweenness_k is None:
        betweenness_k = n if n <= 200 else min(128, n)
    if betweenness_k <= 0:
        bet = {v: 0.0 for v in nodes}
    else:
        k_arg = None if betweenness_k >= n else betweenness_k
        bet = nx.betweenness_centrality(graph, k=k_arg, normalized=True, seed=seed)
    bc = np.asarray([bet.get(v, 0.0) for v in nodes], dtype=np.float32)
    bc = bc / _safe_max(bc)

    return np.stack([in_deg, out_deg, total_deg, pr, bc], axis=1).astype(np.float32)
