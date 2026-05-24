from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import FAMILY_CHOICES, parse_size, size_label, train_config
from .features import FEATURE_NAMES, node_feature_matrix
from .graphs import training_graphs
from .labels import exact_fractional_labels, greedy_labels
from .model import DNDModel, graph_to_dgl


def train(args: argparse.Namespace) -> Path:
    family = args.family.lower()
    target_size = parse_size(args.target_size)
    cfg = train_config(family, target_size, epochs=args.epochs, lr=args.lr)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    graphs = training_graphs(family, seed=args.seed, fast=args.fast)
    samples = []
    for i, graph in enumerate(graphs):
        features = node_feature_matrix(graph, seed=args.seed + i)
        labels = exact_fractional_labels(graph, threshold=args.threshold) if args.exact_labels else greedy_labels(graph, threshold=args.threshold)
        dg, _ = graph_to_dgl(graph)
        samples.append((dg.to(device), torch.tensor(features, dtype=torch.float32, device=device), torch.tensor(labels, dtype=torch.float32, device=device)))

    model = DNDModel(
        in_dim=len(FEATURE_NAMES),
        conv_channels=cfg.conv_channels,
        heads=cfg.heads,
        fc_layers=cfg.fc_layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    log_path = ckpt_dir / f"train_{family}_{size_label(target_size)}.csv"
    with log_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "loss"])
        writer.writeheader()
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            losses = []
            for dg, features, labels in samples:
                optimizer.zero_grad(set_to_none=True)
                pred = model(dg, features)
                loss = F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), labels)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            mean_loss = float(np.mean(losses))
            writer.writerow({"epoch": epoch, "loss": mean_loss})
            print(f"epoch={epoch:03d} loss={mean_loss:.6f}")

    ckpt_path = ckpt_dir / f"dnd_{family}_{size_label(target_size)}.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "family": family,
            "target_size": target_size,
            "config": cfg.__dict__,
            "feature_names": FEATURE_NAMES,
        },
        ckpt_path,
    )
    print(f"saved {ckpt_path}")
    return ckpt_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train DND on small synthetic directed graphs.")
    parser.add_argument("--family", choices=FAMILY_CHOICES, required=True)
    parser.add_argument("--target-size", default="1k")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--fast", action="store_true", help="Use fewer training graphs for smoke tests.")
    parser.add_argument("--exact-labels", action="store_true", help="Use exact labels; practical only for very small graphs.")
    return parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
