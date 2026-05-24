from __future__ import annotations

from dataclasses import dataclass


FAMILY_CHOICES = ("er", "sbm", "spl")
SIZE_LABELS = {"1k": 1_000, "5k": 5_000, "10k": 10_000, "50k": 50_000, "100k": 100_000}


@dataclass(frozen=True)
class TrainConfig:
    conv_channels: tuple[int, ...]
    heads: tuple[int, ...]
    fc_layers: tuple[int, ...]
    epochs: int
    lr: float


def parse_size(value: str | int) -> int:
    if isinstance(value, int):
        return value
    lowered = value.lower()
    if lowered in SIZE_LABELS:
        return SIZE_LABELS[lowered]
    if lowered.endswith("k"):
        return int(float(lowered[:-1]) * 1000)
    return int(lowered)


def size_label(size: int) -> str:
    for label, n in SIZE_LABELS.items():
        if n == size:
            return label
    return str(size)


def train_config(family: str, target_size: int | str, epochs: int | None = None, lr: float | None = None) -> TrainConfig:
    family = family.lower()
    size = parse_size(target_size)
    table_lr = {
        ("er", 1_000): 0.85e-4,
        ("er", 10_000): 0.85e-4,
        ("er", 100_000): 0.85e-4,
        ("sbm", 1_000): 0.45e-4,
        ("sbm", 10_000): 0.42e-4,
        ("sbm", 100_000): 0.42e-4,
        ("spl", 1_000): 0.30e-3,
        ("spl", 10_000): 0.34e-3,
        ("spl", 100_000): 0.29e-3,
    }
    fc = (50, 50, 30, 1) if family == "spl" else (100, 50, 1)
    return TrainConfig(
        conv_channels=(40, 30, 20, 10),
        heads=(5, 5, 5, 5),
        fc_layers=fc,
        epochs=50 if epochs is None else epochs,
        lr=table_lr.get((family, size), table_lr.get((family, 1_000), 1e-4)) if lr is None else lr,
    )
