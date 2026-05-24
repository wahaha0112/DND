from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DNDModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        conv_channels: tuple[int, ...] = (40, 30, 20, 10),
        heads: tuple[int, ...] = (5, 5, 5, 5),
        fc_layers: tuple[int, ...] = (100, 50, 1),
    ) -> None:
        super().__init__()
        try:
            from dgl.nn import GATConv
        except ImportError as exc:
            raise ImportError("DNDModel requires DGL. Run it in the hustserver65 liresolver environment.") from exc

        if len(conv_channels) != len(heads):
            raise ValueError("conv_channels and heads must have the same length")

        self.gat_layers = nn.ModuleList()
        self.residuals = nn.ModuleList()
        current = in_dim
        for out_dim, num_heads in zip(conv_channels, heads):
            if out_dim % num_heads != 0:
                raise ValueError(f"Output channel {out_dim} must be divisible by heads {num_heads}")
            per_head = out_dim // num_heads
            self.gat_layers.append(GATConv(current, per_head, num_heads, allow_zero_in_degree=True))
            self.residuals.append(nn.Linear(current, out_dim))
            current = out_dim

        mlp: list[nn.Module] = []
        for out_dim in fc_layers:
            mlp.append(nn.Linear(current, out_dim))
            current = out_dim
            if out_dim != 1:
                mlp.append(nn.ELU())
        self.mlp = nn.Sequential(*mlp)

    def forward(self, graph, features: torch.Tensor) -> torch.Tensor:
        h = features
        for gat, residual in zip(self.gat_layers, self.residuals):
            z = gat(graph, h).flatten(1)
            h = F.elu(z + residual(h))
        logits = self.mlp(h).squeeze(-1)
        return torch.sigmoid(logits)


def graph_to_dgl(graph):
    try:
        import dgl
    except ImportError as exc:
        raise ImportError("DGL is required for DND training and inference.") from exc

    nodes = list(graph.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    src = [node_to_idx[u] for u, v in graph.edges() if u in node_to_idx and v in node_to_idx]
    dst = [node_to_idx[v] for u, v in graph.edges() if u in node_to_idx and v in node_to_idx]
    dgl_graph = dgl.graph((src, dst), num_nodes=len(nodes))
    dgl_graph = dgl.add_self_loop(dgl_graph)
    return dgl_graph, nodes
