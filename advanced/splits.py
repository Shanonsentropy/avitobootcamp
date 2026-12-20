"""Запросы и разметка для каждого временного интервала."""
import sys

import polars as pl

from src.dataset import build_split
from src.settings import TRAIN, TEST, VALID, WORK

# Поиск обучается раньше ранжировщика. Окно разметки не выходит за границу среза.
WINDOWS = {"search": -42, **TRAIN, "valid": VALID, "frozen": VALID, "test": TEST, "final": -6}
ROOT = WORK / "advanced"


def snapshot(name):
    if name == "final":
        folder = build_split("final")
    else:
        pct = 3 if name.startswith("train") else 5
        folder = build_split(name, WINDOWS[name], percent=pct)
    return folder


def truth(split):
    folder = WORK / split
    return tuple(pl.read_parquet(folder / f"{table}.parquet") for table in ["queries", "labels"])


if __name__ == "__main__":
    for name in sys.argv[1:]:
        snapshot(name)
