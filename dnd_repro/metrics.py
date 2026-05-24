from __future__ import annotations

import networkx as nx
import numpy as np


def lscc_size(graph: nx.DiGraph) -> int:
    if graph.number_of_nodes() == 0:
        return 0
    return max((len(c) for c in nx.strongly_connected_components(graph)), default=0)


def relative_lscc(graph: nx.DiGraph, original_n: int | None = None) -> float:
    denom = original_n or graph.number_of_nodes()
    return 0.0 if denom == 0 else lscc_size(graph) / denom


def normalized_area(curve: list[float]) -> float:
    if not curve:
        return 0.0
    return float(np.trapz(np.asarray(curve, dtype=np.float64)))


def remove_nodes_copy(graph: nx.DiGraph, nodes: list[int] | set[int]) -> nx.DiGraph:
    copy = graph.copy()
    copy.remove_nodes_from(nodes)
    return copy
