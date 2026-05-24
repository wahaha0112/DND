from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _trend_notes(summary: pd.DataFrame) -> list[str]:
    notes: list[str] = []
    for (family, size), group in summary.groupby(["family", "size"]):
        ordered = group.sort_values("area")
        fastest = group.sort_values("elapsed_sec").iloc[0]
        best = ordered.iloc[0]
        dnd = group[group["method"] == "dnd"]
        if dnd.empty:
            continue
        dnd_row = dnd.iloc[0]
        notes.append(
            f"- {family.upper()} {int(size)}: 最优 R={best['method']}({best['area']:.3f}); "
            f"最快={fastest['method']}({fastest['elapsed_sec']:.3f}s); "
            f"DND R={dnd_row['area']:.3f}, time={dnd_row['elapsed_sec']:.3f}s。"
        )
    return notes


def build_report(input_dir: Path, output_path: Path) -> Path:
    frames = [pd.read_csv(path) for path in input_dir.glob("*_metrics.csv")]
    if not frames:
        raise FileNotFoundError(f"No *_metrics.csv files found in {input_dir}")
    df = pd.concat(frames, ignore_index=True)
    summary = df.groupby(["family", "size", "method"], as_index=False)[["area", "elapsed_sec", "removed_count"]].mean()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    table = summary.sort_values(["family", "size", "method"])
    table_lines = [
        "| family | size | method | area | elapsed_sec | removed_count |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in table.itertuples(index=False):
        table_lines.append(
            f"| {row.family} | {int(row.size)} | {row.method} | "
            f"{float(row.area):.6f} | {float(row.elapsed_sec):.6f} | {float(row.removed_count):.3f} |"
        )

    lines = [
        "# DND Synthetic Reproduction Report",
        "",
        "## Summary",
        "",
        "本报告汇总合成有向网络 ER/SBM/SPL 上的 DND 与 baseline 复现实验结果。指标 `area` 为相对 LSCC 曲线下面积，越小表示拆解效果越好；`elapsed_sec` 越小表示速度越快。",
        "",
        "## Aggregated Metrics",
        "",
        *table_lines,
        "",
        "## Trend Check",
        "",
        *_trend_notes(summary),
        "",
        "## Notes",
        "",
        "- 当前复现目标是趋势一致，不追求论文数值逐点一致。",
        "- 大规模 synthetic baseline 需要反复重算图指标，耗时会明显高于 DND；若使用批量评估，`area` 为线性插值近似值。",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a markdown report for synthetic DND experiments.")
    parser.add_argument("--input", default="outputs/metrics")
    parser.add_argument("--output", default="outputs/figures/synthetic_report.md")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    build_report(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
