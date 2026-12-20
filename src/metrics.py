import polars as pl

from .settings import K, KEY


def dcg(rank):
    gain = pl.col("gain") / (pl.col(rank) + 1).log(2)
    return gain.filter(pl.col(rank) <= 10).sum()


def evaluate(queries, labels, top):
    # Идеальный список считаем до соединения с результатом поиска.
    ideal = (
        labels.sort(["request_id", "gain", "item_id"], descending=[False, True, False])
        .with_columns(pos=pl.col("item_id").cum_count().over("request_id"))
        .group_by("request_id")
        .agg(n=pl.len(), idcg=dcg("pos"))
    )
    hits = (
        top.select(*KEY, "rank")
        .filter(pl.col("rank") <= K)
        .join(labels, on=KEY)
        .group_by("request_id")
        .agg(hits=pl.len(), hits10=(pl.col("rank") <= 10).sum(), dcg=dcg("rank"))
    )
    # Пустая выдача при наличии целей получает ноль. Если целей нет,
    # n остаётся null и запрос не участвует в среднем по качеству.
    return (
        queries.select("request_id", "user_id")
        .join(ideal, on="request_id", how="left")
        .join(hits, on="request_id", how="left")
        .with_columns(pl.col("hits", "hits10", "dcg").fill_null(0))
        .select(
            "request_id", "user_id",
            recall100=pl.col("hits") / pl.col("n"),
            recall10=pl.col("hits10") / pl.col("n"),
            ndcg10=pl.col("dcg") / pl.col("idcg"),
        )
    )


def summary(scores):
    return scores.select(
        requests=pl.len(),
        labeled=pl.col("ndcg10").count(),
        recall100=pl.col("recall100").mean(),
        recall10=pl.col("recall10").mean(),
        ndcg10=pl.col("ndcg10").mean(),
    ).row(0, named=True)
