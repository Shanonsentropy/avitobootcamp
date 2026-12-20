import polars as pl

from .dataset import COUNTERS
from .settings import BATCH, K, SEGMENT

WEIGHTS = {
    "pop_rank": 0.5,
    "local_rank": 0.65,
    "pair_rank": 1.2,
    "norm_rank": 0.65,
}


def rank_by(rows, group, scores, name):
    # При равных оценках меньший ID идёт первым независимо от порядка после join.
    keys = [*group, *scores, "item_id"]
    descending = [False] * len(group) + [True] * len(scores) + [False]
    return rows.sort(keys, descending=descending).with_columns(
        pl.col("item_id").cum_count().over(group).alias(name)
    )


def popular(items, local=False):
    keys = [*SEGMENT, "loc"] if local else SEGMENT
    rank = "local_rank" if local else "pop_rank"
    # Оставляем запас на саму опору и карточки с предыдущими контактами.
    limit = K + (20 if local else 40)
    rows = items.select(*keys, "pos", "item_id", "day", "views")
    ranked = rank_by(rows, keys, ["day", "views"], rank)
    return ranked.filter(pl.col(rank) <= limit).select(*keys, "pos", rank)


def neighbors(edges, items):
    attrs = items.select("item_id", *SEGMENT, "pos", "views")
    counts = attrs.select(anchor="item_id", anchor_views="views")
    rows = edges.join(attrs, on="item_id").join(counts, on="anchor", how="left")
    # Снижаем вес переходов к карточкам, которые часто открывают отовсюду.
    denominator = (
        (pl.col("views").cast(pl.Float64) + 1) * (pl.col("anchor_views").fill_null(0) + 1)
    ).sqrt()
    rows = rows.with_columns(norm=pl.col("score_sum") / denominator)
    keys = ["anchor", *SEGMENT]
    rows = rank_by(rows, keys, ["score_sum"], "pair_rank")
    rows = rank_by(rows, keys, ["norm"], "norm_rank")
    return rows.drop("anchor_views", "views", "item_id")


def batches(folder):
    # pos — номер строки в текущем снимке. Вместо трёх больших соединений
    # с карточками добавим их признаки один раз, уже после удаления дублей.
    items = pl.read_parquet(folder / "items.parquet").with_row_index("pos")
    region = popular(items)
    local = popular(items, local=True)
    links = neighbors(pl.read_parquet(folder / "edges.parquet"), items)
    attrs = items.select("item_id", *COUNTERS, "age", item_loc="loc")
    del items

    contacts = pl.read_parquet(folder / "contacts.parquet")
    personal = pl.read_parquet(folder / "personal.parquet")
    queries = pl.read_parquet(folder / "queries.parquet")
    keys = ["request_id", "pos"]
    for batch in queries.iter_slices(BATCH):
        anchors = batch["anchor"].unique()
        matched = links.filter(pl.col("anchor").is_in(anchors.implode()))
        sources = [
            batch.join(region, on=SEGMENT).select(*keys, "pop_rank"),
            batch.join(local, on=[*SEGMENT, "loc"]).select(*keys, "local_rank"),
            batch.join(matched, on=["anchor", *SEGMENT]).select(
                *keys, "pair_rank", "norm_rank", "score_sum", "norm",
                "freq", "buyers", "distance", "pair_age",
            ),
        ]
        rows = pl.concat(sources, how="diagonal").group_by(keys).max()
        context = batch.select("request_id", "user_id", "loc", "anchor", "anchor_views", "user_size")
        pool = (
            rows.hstack(attrs[rows["pos"]]).drop("pos")
            .join(context, on="request_id")
            .filter(pl.col("anchor") != pl.col("item_id"))
            .join(contacts, on=["user_id", "item_id"], how="anti")
        )
        yield batch, pool, personal


def retrieve(pool, source=None, k=K):
    # У счётчиков просмотров и весов графа разные шкалы. Объединяем по местам.
    weights = WEIGHTS if source is None else {source: 1.0}
    score = sum((weight / (pl.col(rank) + 10)).fill_null(0) for rank, weight in weights.items())
    rows = pool.with_columns(score=score).filter(pl.col("score") > 0)
    return rank_by(rows, ["request_id"], ["score"], "rank").filter(pl.col("rank") <= k)
