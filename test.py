import numpy as np
import polars as pl

from src.dataset import build_split
from src.metrics import evaluate, summary
from src.ranking import features, load_model, rerank
from src.retrieval import batches, retrieve
from src.settings import SEED, TEST, WORK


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
    model = load_model(WORK / "model.cbm")
    folder = build_split("test", TEST)
    labels = pl.read_parquet(folder / "labels.parquet")
    variants = {"region": "pop_rank", "local": "local_rank", "graph": "pair_rank", "mix": None}
    results = {name: [] for name in [*variants, "catboost"]}
    for queries, pool, personal in batches(folder):
        truth = labels.join(queries.select("request_id"), on="request_id", how="semi")
        for name, source in variants.items():
            top = retrieve(pool, source)
            results[name].append(evaluate(queries, truth, top))
            if name == "mix":
                ranked = rerank(model, features(top, personal))
                results["catboost"].append(evaluate(queries, truth, ranked))

    scores = {name: pl.concat(parts) for name, parts in results.items()}
    table = pl.DataFrame([dict(name=name, **summary(frame)) for name, frame in scores.items()])
    table.write_csv(WORK / "test.csv")
    print(table)
    low, high = bootstrap(scores["mix"], scores["catboost"])
    print(f"Изменение NDCG@10 после ранжирования, 95% интервал [{low:.5f}, {high:.5f}]")


if __name__ == "__main__":
    evaluate_test()
