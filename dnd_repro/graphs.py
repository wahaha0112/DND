from __future__ import annotations

import math
import random
from collections.abc import Iterator

import networkx as nx
import numpy as np

from .config import FAMILY_CHOICES


def _rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _clean_digraph(graph: nx.DiGraph) -> nx.DiGraph:
    graph = nx.DiGraph(graph)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    graph.add_nodes_from(range(graph.number_of_nodes()))
    return graph


def generate_er(n: int, p: float | None = None, seed: int | None = None) -> nx.DiGraph:
    rng = _rng(seed)
    if p is None:
        p = float(rng.uniform(3.0 / max(n - 1, 1), 8.0 / max(n - 1, 1)))
    if n < 5_000:
        return _clean_digraph(nx.gnp_random_graph(n, p, seed=seed, directed=True))
    edge_count = int(rng.poisson(p * n * (n - 1)))
    edges: set[tuple[int, int]] = set()
    attempts = 0
    while len(edges) < edge_count and attempts < edge_count * 20:
        attempts += 1
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n))
        if u != v:
            edges.add((u, v))
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    return graph


def _sample_block_edges(
    edges: set[tuple[int, int]],
    src_nodes: np.ndarray,
    dst_nodes: np.ndarray,
    expected_edges: float,
    rng: np.random.Generator,
    same_block: bool,
) -> None:
    count = int(rng.poisson(expected_edges))
    if count <= 0:
        return
    attempts = 0
    target = len(edges) + count
    while len(edges) < target and attempts < count * 20:
        attempts += 1
        u = int(rng.choice(src_nodes))
        v = int(rng.choice(dst_nodes))
        if (not same_block or u != v) and u != v:
            edges.add((u, v))


def generate_sbm(n: int, blocks: int | None = None, seed: int | None = None) -> nx.DiGraph:
    rng = _rng(seed)
    blocks = int(blocks or rng.integers(2, 6))
    cuts = sorted(rng.choice(np.arange(1, n), size=blocks - 1, replace=False).tolist()) if blocks > 1 else []
    sizes = np.diff([0, *cuts, n]).tolist()
    if n <= 100:
        probs = rng.uniform(0.1, 0.4, size=(blocks, blocks))
    else:
        # Keep test graphs sparse; using the small-graph training probabilities
        # literally would create billions of edges at 100K nodes.
        expected_degree = float(rng.uniform(4.0, 9.0))
        base = expected_degree / max(n, 1)
        probs = rng.uniform(0.4 * base, 1.8 * base, size=(blocks, blocks))
        for i in range(blocks):
            probs[i, i] = rng.uniform(1.2 * base, 2.5 * base)
    if n <= 1_000:
        graph = nx.stochastic_block_model(sizes, probs, seed=seed, directed=True, selfloops=False)
        return _clean_digraph(nx.convert_node_labels_to_integers(graph))

    offsets = np.cumsum([0, *sizes])
    node_blocks = [np.arange(offsets[i], offsets[i + 1]) for i in range(blocks)]
    edges: set[tuple[int, int]] = set()
    for i, src_nodes in enumerate(node_blocks):
        for j, dst_nodes in enumerate(node_blocks):
            possible = len(src_nodes) * len(dst_nodes)
            if i == j:
                possible -= len(src_nodes)
            _sample_block_edges(edges, src_nodes, dst_nodes, probs[i, j] * possible, rng, same_block=i == j)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    return graph


def _powerlaw_weights(n: int, gamma: float, rng: np.random.Generator) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=np.float64)
    weights = np.power(ranks, -1.0 / max(gamma - 1.0, 0.05))
    rng.shuffle(weights)
    weights /= weights.sum()
    return weights


def generate_spl(
    n: int,
    m: int | None = None,
    gamma_in: float | None = None,
    gamma_out: float | None = None,
    seed: int | None = None,
) -> nx.DiGraph:
    rng = _rng(seed)
    gamma_in = float(gamma_in or rng.uniform(2.0, 2.9))
    gamma_out = float(gamma_out or rng.uniform(2.0, 2.9))
    if m is None:
        m = min(n * 4, n * (n - 1))
    m = min(int(m), n * (n - 1))
    src_w = _powerlaw_weights(n, gamma_out, rng)
    dst_w = _powerlaw_weights(n, gamma_in, rng)
    edges: set[tuple[int, int]] = set()
    attempts = 0
    while len(edges) < m and attempts < m * 40:
        attempts += 1
        u = int(rng.choice(n, p=src_w))
        v = int(rng.choice(n, p=dst_w))
        if u != v:
            edges.add((u, v))
    while len(edges) < m:
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n))
        if u != v:
            edges.add((u, v))
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    return graph


def generate_graph(family: str, n: int, seed: int | None = None) -> nx.DiGraph:
    family = family.lower()
    if family == "er":
        return generate_er(n, seed=seed)
    if family == "sbm":
        return generate_sbm(n, seed=seed)
    if family == "spl":
        m = 100 if n <= 25 else min(n * 4, n * (n - 1))
        return generate_spl(n, m=m, seed=seed)
    raise ValueError(f"Unknown family {family!r}; expected one of {FAMILY_CHOICES}")


def training_graphs(family: str, seed: int = 0, fast: bool = False) -> list[nx.DiGraph]:
    rng = random.Random(seed)
    graphs: list[nx.DiGraph] = []
    if family == "er":
        count = 12 if fast else 70
        probs = np.linspace(0.10, 0.45, count)
        graphs = [generate_er(25, float(p), seed=rng.randrange(10**9)) for p in probs]
    elif family == "sbm":
        count = 12 if fast else 80
        graphs = [generate_sbm(25, seed=rng.randrange(10**9)) for _ in range(count)]
    elif family == "spl":
        count = 18 if fast else 150
        edge_choices = [100, 150, 200]
        for i in range(count):
            graphs.append(generate_spl(25, m=edge_choices[i % 3], seed=rng.randrange(10**9)))
    else:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILY_CHOICES}")
    return graphs


def test_graphs(family: str, sizes: list[int], instances: int, seed: int = 1) -> Iterator[tuple[int, int, nx.DiGraph]]:
    rng = random.Random(seed)
    for size in sizes:
        for instance in range(instances):
            yield size, instance, generate_graph(family, size, seed=rng.randrange(10**9))
