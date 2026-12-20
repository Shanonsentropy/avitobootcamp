"""Абляция на validation. Убираем из профиля все события после общей границы."""
import json

import polars as pl

from src.metrics import evaluate, summary
from src.settings import WORK
from .blend import order, scores, load_rankers
from .search import candidates, load_search
from .splits import ROOT, snapshot, truth
from . import graph, peers


def compare():
    folder = snapshot("frozen")
    graph.build("frozen")
    peers.build("frozen")
    q, labels = truth("frozen")
    # Строки запросов и цели одинаковы с validation, меняется только префикс ID.
    for table in ("queries", "labels"):
        def rows(path):
            rows = pl.read_parquet(path / f"{table}.parquet")
            return rows.with_columns(pl.col("request_id").str.replace("^frozen_", "valid_")).sort(rows.columns)
        assert rows(folder).equals(rows(WORK / "valid"))
    candidates("frozen", load_search())
    models = load_rankers(ROOT)
    data = pl.read_parquet(ROOT / "frozen.parquet")
    ranked = order(scores(data, models), list(models))
    result = summary(evaluate(q, labels, ranked))
    print(result)
    (ROOT / "frozen.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    compare()
