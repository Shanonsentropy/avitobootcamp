"""Сравнение с предыдущей моделью на отложенном временном срезе."""
import numpy as np
import polars as pl

from advanced.blend import load_rankers, scores as predict_scores, order
from advanced.splits import ROOT, truth
from src.metrics import evaluate, summary
from src.ranking import features, load_model, rerank
from src.retrieval import batches, retrieve
from src.settings import ROOT as PROJECT, SEED, WORK


def bootstrap(before, after, repeats=2000):
    # При повторной выборке сохраняем вместе все запросы одного покупателя.
    groups = (
        after.join(before.select("request_id", "ndcg10"), on="request_id", suffix="_old")
        .group_by("user_id")
        .agg(
            n=pl.col("ndcg10").count(),
            diff=(pl.col("ndcg10") - pl.col("ndcg10_old")).sum(),
        )
        .sort("user_id")
        .select("n", "diff")
        .to_numpy()
    )
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(repeats):
        ids = rng.integers(len(groups), size=len(groups))
        n, diff = groups[ids].sum(axis=0)
        if n:
            values.append(diff / n)
    return np.quantile(values, [0.025, 0.975])


def evaluate_test():
    queries, labels = truth("test")
    models = load_rankers(ROOT)
    top = pl.read_parquet(ROOT / "test.parquet")
    new_order = order(predict_scores(top, models), list(models))
    base = load_model(PROJECT / "advanced/models/baseline.cbm")
    parts = [rerank(base, features(retrieve(pool), prior)) for _, pool, prior in batches(WORK / "test")]
    scores = {
        "previous": evaluate(queries, labels, pl.concat(parts)),
        "search": evaluate(queries, labels, top),
        "ranker": evaluate(queries, labels, new_order),
    }
    rows = []
    for name, stats in scores.items():
        low, high = bootstrap(stats, scores["ranker"])
        rows.append(dict(name=name, **summary(stats), delta_low=low, delta_high=high))
        print(rows[-1], flush=True)
    pl.DataFrame(rows).write_csv(ROOT / "rank_test.csv")


if __name__ == "__main__":
    evaluate_test()
