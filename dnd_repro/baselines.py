from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import networkx as nx

from .metrics import lscc_size, normalized_area


@dataclass
class DismantleResult:
    method: str
    curve: list[float]
    removed: list[int]
    elapsed_sec: float

    @property
    def area(self) -> float:
        return normalized_area(self.curve)


def _best_by_score(graph: nx.DiGraph, scorer: Callable[[nx.DiGraph], dict[int, float]]) -> int:
    scores = scorer(graph)
    if not scores:
        return next(iter(graph.nodes()))
    return max(scores, key=lambda node: (scores[node], graph.in_degree(node) + graph.out_degree(node), -node))


def _degree_scorer(kind: str) -> Callable[[nx.DiGraph], dict[int, float]]:
    def scorer(graph: nx.DiGraph) -> dict[int, float]:
        if kind == "in":
            return {n: float(graph.in_degree(n)) for n in graph.nodes()}
        if kind == "out":
            return {n: float(graph.out_degree(n)) for n in graph.nodes()}
        return {n: float(graph.in_degree(n) + graph.out_degree(n)) for n in graph.nodes()}

    return scorer


def _pagerank_scorer(graph: nx.DiGraph) -> dict[int, float]:
    try:
        return nx.pagerank(graph, max_iter=100, tol=1e-6)
    except nx.PowerIterationFailedConvergence:
        return {n: 1.0 for n in graph.nodes()}


def _corehd_pick(graph: nx.DiGraph) -> int:
    return _corehd_order(graph, 1)[0]


def _corehd_order(graph: nx.DiGraph, limit: int) -> list[int]:
    undirected = graph.to_undirected()
    core_numbers = nx.core_number(undirected) if undirected.number_of_edges() else {n: 0 for n in graph.nodes()}
    two_core_nodes = [n for n, c in core_numbers.items() if c >= 2]
    pool = two_core_nodes or list(graph.nodes())
    return sorted(pool, key=lambda n: (graph.in_degree(n) + graph.out_degree(n), graph.in_degree(n), -n), reverse=True)[:limit]


def _extend_curve(curve: list[float], new_value: float, steps: int) -> None:
    if steps <= 0:
        return
    old_value = curve[-1] if curve else new_value
    for i in range(1, steps + 1):
        curve.append(old_value + (new_value - old_value) * (i / steps))


def dismantle_adaptive(
    graph: nx.DiGraph,
    method: str,
    threshold: float = 0.1,
    max_steps: int | None = None,
    batch_size: int = 1,
) -> DismantleResult:
    method = method.lower()
    work = graph.copy()
    original_n = max(graph.number_of_nodes(), 1)
    curve = [lscc_size(work) / original_n]
    removed: list[int] = []
    started = time.perf_counter()
    max_steps = max_steps or original_n
    batch_size = max(1, batch_size)

    scorers = {
        "r-id": _degree_scorer("in"),
        "r-od": _degree_scorer("out"),
        "r-sd": _degree_scorer("sum"),
        "pagerank": _pagerank_scorer,
    }

    while work.number_of_nodes() and curve[-1] > threshold and len(removed) < max_steps:
        limit = min(batch_size, max_steps - len(removed), work.number_of_nodes())
        if method == "corehd":
            batch = _corehd_order(work, limit)
        elif method in scorers:
            scores = scorers[method](work)
            batch = sorted(scores, key=lambda node: (scores[node], work.in_degree(node) + work.out_degree(node), -node), reverse=True)[:limit]
        else:
            raise ValueError(f"Unknown adaptive method {method!r}")
        if not batch:
            break
        work.remove_nodes_from(batch)
        removed.extend(batch)
        _extend_curve(curve, lscc_size(work) / original_n, len(batch))
    return DismantleResult(method=method, curve=curve, removed=removed, elapsed_sec=time.perf_counter() - started)


def dismantle_order(graph: nx.DiGraph, order: list[int], method: str = "dnd", threshold: float = 0.1, batch_size: int = 1) -> DismantleResult:
    work = graph.copy()
    original_n = max(graph.number_of_nodes(), 1)
    curve = [lscc_size(work) / original_n]
    removed: list[int] = []
    started = time.perf_counter()
    batch_size = max(1, batch_size)
    for start in range(0, len(order), batch_size):
        if curve[-1] <= threshold:
            break
        batch = [node for node in order[start : start + batch_size] if work.has_node(node)]
        if batch:
            work.remove_nodes_from(batch)
            removed.extend(batch)
            _extend_curve(curve, lscc_size(work) / original_n, len(batch))
    return DismantleResult(method=method, curve=curve, removed=removed, elapsed_sec=time.perf_counter() - started)
