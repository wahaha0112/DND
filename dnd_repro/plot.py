from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def plot(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    input_dir = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_csv(path) for path in input_dir.glob("*_metrics.csv")]
    if not frames:
        raise FileNotFoundError(f"No *_metrics.csv files found in {input_dir}")
    df = pd.concat(frames, ignore_index=True)
    summary = df.groupby(["family", "size", "method"], as_index=False)[["area", "elapsed_sec"]].mean()

    methods = ["dnd", "corehd", "pagerank", "r-sd", "r-id", "r-od"]
    families = sorted(summary["family"].unique())
    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 4), squeeze=False)
    for ax, family in zip(axes[0], families):
        sub = summary[summary["family"] == family]
        labels = []
        values = []
        for method in methods:
            method_sub = sub[sub["method"] == method]
            if method_sub.empty:
                continue
            labels.append(method.upper() if method.startswith("r-") else method)
            values.append(method_sub["area"].sum())
        ax.bar(labels, values)
        ax.set_title(f"Dismantling synthetic {family.upper()} networks")
        ax.set_ylabel("R")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "fig4_synthetic_r.png", dpi=200)

    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 4), squeeze=False)
    for ax, family in zip(axes[0], families):
        sub = summary[summary["family"] == family]
        for method in methods:
            method_sub = sub[sub["method"] == method].sort_values("size")
            if not method_sub.empty:
                ax.plot(method_sub["size"], method_sub["elapsed_sec"], marker="o", label=method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{family.upper()} dismantling time")
        ax.set_xlabel("N")
        ax.set_ylabel("seconds")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "fig5_runtime.png", dpi=200)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(f"saved figures to {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot DND reproduction metrics.")
    parser.add_argument("--input", required=True, help="Directory containing *_metrics.csv files.")
    parser.add_argument("--output-dir", default="outputs/figures")
    return parser


def main() -> None:
    plot(build_parser().parse_args())


if __name__ == "__main__":
    main()
