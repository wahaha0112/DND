import math

import pytest

from dnd_repro.baselines import dismantle_adaptive
from dnd_repro.config import train_config
from dnd_repro.graphs import generate_er, generate_sbm, generate_spl
from dnd_repro.labels import exact_fractional_labels, greedy_labels
from dnd_repro.metrics import lscc_size, normalized_area


def test_graph_generators_are_directed():
    for graph in [generate_er(25, seed=1), generate_sbm(25, seed=2), generate_spl(25, m=80, seed=3)]:
        assert graph.is_directed()
        assert graph.number_of_nodes() == 25
        assert all(u != v for u, v in graph.edges())


def test_large_sbm_is_sparse():
    graph = generate_sbm(1000, seed=9)
    assert graph.number_of_nodes() == 1000
    assert graph.number_of_edges() < 20000


def test_large_er_generation_is_sparse():
    graph = generate_er(10000, seed=11)
    assert graph.number_of_nodes() == 10000
    assert graph.number_of_edges() < 120000


def test_lscc_and_area():
    graph = generate_er(20, p=0.2, seed=4)
    assert 0 <= lscc_size(graph) <= 20
    assert math.isclose(normalized_area([1.0, 0.5, 0.0]), 1.0)


def test_greedy_labels_shape():
    graph = generate_er(12, p=0.25, seed=5)
    labels = greedy_labels(graph, threshold=0.1)
    assert labels.shape == (12,)
    assert labels.min() >= 0
    assert labels.max() <= 1


def test_exact_labels_small_graph():
    graph = generate_er(8, p=0.3, seed=6)
    labels = exact_fractional_labels(graph, threshold=0.1, max_n=8)
    assert labels.shape == (8,)
    assert labels.min() >= 0
    assert labels.max() <= 1


def test_adaptive_baseline_reaches_threshold():
    graph = generate_er(30, p=0.18, seed=7)
    result = dismantle_adaptive(graph, "r-sd", threshold=0.1)
    assert result.curve[-1] <= 0.1 or len(result.removed) == graph.number_of_nodes()
    assert result.area >= 0


def test_batched_baseline_keeps_per_node_curve():
    graph = generate_er(40, p=0.15, seed=10)
    result = dismantle_adaptive(graph, "r-sd", threshold=0.1, batch_size=5)
    assert len(result.curve) == len(result.removed) + 1
    assert result.curve[-1] <= 0.1 or len(result.removed) == graph.number_of_nodes()


def test_model_forward_if_dgl_available():
    dgl = pytest.importorskip("dgl")
    torch = pytest.importorskip("torch")
    from dnd_repro.features import FEATURE_NAMES, node_feature_matrix
    from dnd_repro.model import DNDModel, graph_to_dgl

    graph = generate_er(16, p=0.2, seed=8)
    dg, _ = graph_to_dgl(graph)
    model = DNDModel(len(FEATURE_NAMES), conv_channels=(10,), heads=(5,), fc_layers=(8, 1))
    features = torch.tensor(node_feature_matrix(graph), dtype=torch.float32)
    out = model(dg, features)
    assert out.shape == (16,)
    assert torch.all(out >= 0)
    assert torch.all(out <= 1)


def test_table_hyperparameters():
    assert train_config("er", "1k").fc_layers == (100, 50, 1)
    assert train_config("spl", "100k").fc_layers == (50, 50, 30, 1)
