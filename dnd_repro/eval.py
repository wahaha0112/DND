from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from .baselines import dismantle_adaptive, dismantle_order
from .config import FAMILY_CHOICES, parse_size, size_label, train_config
from .features import FEATURE_NAMES, node_feature_matrix
from .graphs import test_graphs
from .model import DNDModel, graph_to_dgl


METHODS = ("dnd", "corehd", "r-id", "r-od", "r-sd", "pagerank")


def _load_model(path: Path, family: str, target_size: int, device: torch.device) -> DNDModel:
    ckpt = torch.load(path, map_location=device)
    cfg_dict = ckpt.get("config") or train_config(family, target_size).__dict__
    model = DNDModel(
        in_dim=len(FEATURE_NAMES),
        conv_channels=tuple(cfg_dict["conv_channels"]),
        heads=tuple(cfg_dict["heads"]),
        fc_layers=tuple(cfg_dict["fc_layers"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def _dnd_order(model: DNDModel, graph, device: torch.device, seed: int, betweenness_k: int | None, pagerank_feature: bool) -> list[int]:
    features = node_feature_matrix(graph, seed=seed, betweenness_k=betweenness_k, pagerank_feature=pagerank_feature)
    dg, nodes = graph_to_dgl(graph)
    with torch.no_grad():
        pred = model(dg.to(device), torch.tensor(features, dtype=torch.float32, device=device)).detach().cpu().numpy()
    return [node for _, node in sorted(zip(pred, nodes), key=lambda item: (item[0], graph.in_degree(item[1]) + graph.out_degree(item[1])), reverse=True)]


def evaluate(args: argparse.Namespace) -> Path:
    family = args.family.lower()
    sizes = [parse_size(s) for s in args.sizes]
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.output_dir)
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    methods = [m.lower() for m in args.methods]

    models: dict[int, DNDModel] = {}
    if "dnd" in methods:
        for size in sizes:
            ckpt = Path(args.checkpoint) if args.checkpoint else out_dir / "checkpoints" / f"dnd_{family}_{size_label(size)}.pt"
            if not ckpt.exists():
                fallback = out_dir / "checkpoints" / f"dnd_{family}_1k.pt"
                ckpt = fallback if fallback.exists() else ckpt
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing checkpoint for DND: {ckpt}")
            models[size] = _load_model(ckpt, family, size, device)

    csv_path = metrics_dir / f"{family}_metrics.csv"
    file_exists = csv_path.exists()
    mode = "a" if args.append else "w"
    with csv_path.open(mode, newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["family", "size", "instance", "method", "area", "elapsed_sec", "removed_count", "final_relative_lscc", "curve"],
        )
        if mode == "w" or not file_exists:
            writer.writeheader()
        for size, instance, graph in test_graphs(family, sizes, args.instances, seed=args.seed):
            print(f"evaluating family={family} size={size} instance={instance} nodes={graph.number_of_nodes()} edges={graph.number_of_edges()}")
            for method in methods:
                if method == "dnd":
                    started = time.perf_counter()
                    order = _dnd_order(
                        models[size],
                        graph,
                        device,
                        seed=args.seed + instance,
                        betweenness_k=args.betweenness_k,
                        pagerank_feature=not args.no_pagerank_feature,
                    )
                    result = dismantle_order(graph, order, method="dnd", threshold=args.threshold, batch_size=args.batch_size)
                    result.elapsed_sec += time.perf_counter() - started
                else:
                    result = dismantle_adaptive(graph, method, threshold=args.threshold, max_steps=args.max_steps, batch_size=args.batch_size)
                writer.writerow(
                    {
                        "family": family,
                        "size": size,
                        "instance": instance,
                        "method": result.method,
                        "area": result.area,
                        "elapsed_sec": result.elapsed_sec,
                        "removed_count": len(result.removed),
                        "final_relative_lscc": result.curve[-1] if result.curve else 0,
                        "curve": " ".join(f"{v:.6f}" for v in result.curve),
                    }
                )
                fh.flush()
                print(f"  {method}: R={result.area:.3f} time={result.elapsed_sec:.3f}s removed={len(result.removed)}")
    print(f"saved {csv_path}")
    return csv_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate DND and directed dismantling baselines.")
    parser.add_argument("--family", choices=FAMILY_CHOICES, required=True)
    parser.add_argument("--sizes", nargs="+", default=["1000"])
    parser.add_argument("--instances", type=int, default=1)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--append", action="store_true", help="Append rows to an existing metrics CSV instead of overwriting it.")
    parser.add_argument("--batch-size", type=int, default=1, help="Remove this many nodes between score/LSCC recomputation steps.")
    parser.add_argument("--betweenness-k", type=int, default=None, help="Approximation samples for betweenness features; use 0 to disable.")
    parser.add_argument("--no-pagerank-feature", action="store_true", help="Set DND PageRank input feature to zero during evaluation.")
    return parser


def main() -> None:
    evaluate(build_parser().parse_args())


if __name__ == "__main__":
    main()
