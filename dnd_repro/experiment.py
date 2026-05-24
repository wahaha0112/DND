from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import FAMILY_CHOICES


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    for family in args.families:
        ckpt = output_dir / "checkpoints" / f"dnd_{family}_1k.pt"
        if args.train and (args.force_train or not ckpt.exists()):
            train_cmd = [
                sys.executable,
                "-m",
                "dnd_repro.train",
                "--family",
                family,
                "--target-size",
                "1k",
                "--output-dir",
                args.output_dir,
            ]
            if args.epochs is not None:
                train_cmd += ["--epochs", str(args.epochs)]
            if args.fast_train:
                train_cmd.append("--fast")
            _run(train_cmd)

        if args.eval:
            eval_cmd = [
                sys.executable,
                "-m",
                "dnd_repro.eval",
                "--family",
                family,
                "--sizes",
                *[str(size) for size in args.sizes],
                "--instances",
                str(args.instances),
                "--output-dir",
                args.output_dir,
                "--methods",
                *args.methods,
            ]
            if args.max_steps is not None:
                eval_cmd += ["--max-steps", str(args.max_steps)]
            if args.append:
                eval_cmd.append("--append")
            if args.batch_size is not None:
                eval_cmd += ["--batch-size", str(args.batch_size)]
            if args.betweenness_k is not None:
                eval_cmd += ["--betweenness-k", str(args.betweenness_k)]
            if args.no_pagerank_feature:
                eval_cmd.append("--no-pagerank-feature")
            _run(eval_cmd)

    if args.plot:
        _run([sys.executable, "-m", "dnd_repro.plot", "--input", str(output_dir / "metrics"), "--output-dir", str(output_dir / "figures")])
        _run([sys.executable, "-m", "dnd_repro.report", "--input", str(output_dir / "metrics"), "--output", str(output_dir / "figures" / "synthetic_report.md")])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run synthetic DND reproduction experiments.")
    parser.add_argument("--families", nargs="+", choices=FAMILY_CHOICES, default=list(FAMILY_CHOICES))
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 10000, 100000])
    parser.add_argument("--instances", type=int, default=10)
    parser.add_argument("--methods", nargs="+", default=["dnd", "corehd", "r-id", "r-od", "r-sd", "pagerank"])
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--betweenness-k", type=int, default=None)
    parser.add_argument("--no-pagerank-feature", action="store_true")
    parser.add_argument("--fast-train", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--append", action="store_true", help="Append evaluation rows to existing metrics files.")
    parser.add_argument("--no-train", dest="train", action="store_false")
    parser.add_argument("--no-eval", dest="eval", action="store_false")
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.set_defaults(train=True, eval=True, plot=True)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
