"""Поиск по покупателям с пересечением недавней истории в том же сегменте."""
import sys

import polars as pl

from src.data import events, cutoff
from src.settings import SEGMENT, DAY, HOUR, WORK
from .graph import SHOPPER
from .splits import WINDOWS


def signatures(q, recent):
    past = (
        recent.filter((pl.col("item_id") != pl.col("anchor")) & (pl.col("user_rank") <= 12))
        .select(
            "qid", "item_id",
            weight=((1 + 0.6 * pl.col("favorite")) /
                    ((1 + pl.col("hours").log1p()) * pl.col("user_rank").sqrt())).cast(pl.Float32),
        )
    )
    anchors = q.select("qid", item_id="anchor", weight=pl.lit(1.5, dtype=pl.Float32))
    return pl.concat([anchors, past]).join(q.select("qid", "user_id", *SEGMENT), on="qid")


def visitors(history, inputs, start):
    # Ограничиваем список покупателей у массовых карточек, иначе одно объявление
    # с несколькими тысячами зрителей может занять целый пакет.
    indexes = history.filter(pl.col("item_id").is_in(inputs["item_id"].unique().implode()))
    viewers = (
        indexes.group_by("item_id", *SHOPPER).agg(pl.col("idx").max(), pl.col("ts").max())
        .with_columns(audience=pl.len().over("item_id"))
        .sort(["item_id", "ts", "user_id"], descending=[False, True, False])
        .filter(pl.col("idx").cum_count().over("item_id") <= 150)
        .with_columns(
            relevance=(1 / ((1 + (start - pl.col("ts")) / (3 * DAY)) *
                            (3 + pl.col("audience")).log())).cast(pl.Float32)
        )
        .rename({"user_id": "peer"})
    )
    return viewers


def suggest(keys, index, history, radius=18):
    # Похожие пользователи голосуют один раз за объявление. Текущий покупатель
    # исключается, поскольку его собственные действия даёт отдельный источник.
    matched = (
        keys.join(index, on=["item_id", *SEGMENT])
        .filter(pl.col("peer") != pl.col("user_id"))
        .with_columns(vote=pl.col("weight") * pl.col("relevance"))
        .sort(["qid", "peer", "vote", "idx"], descending=[False, False, True, False])
        .group_by("qid", "peer", *SEGMENT)
        .agg(overlap=pl.len(), affinity=pl.col("vote").sum().round(6),
             center=pl.col("idx").first(), center_ts=pl.col("ts").first())
        .sort(["qid", "overlap", "affinity", "peer"], descending=[False, True, True, False])
        .filter(pl.col("peer").cum_count().over("qid") <= 24)
    )
    center = pl.col("center").cast(pl.Int64)
    nearby = matched.with_columns(
        idx=pl.int_ranges((center - radius).clip(lower_bound=0),
                          (center + radius + 1).clip(upper_bound=len(history)))
    ).explode("idx")
    right = history[nearby["idx"]]
    seconds = (right["ts"] - nearby["center_ts"]).abs() / 1_000_000
    keep = (right["user_id"] == nearby["peer"]) & (seconds <= DAY / 1_000_000)
    for col in SEGMENT:
        keep &= right[col] == nearby[col]
    votes = nearby.with_columns(
        right["item_id"],
        value=nearby["affinity"] * nearby["overlap"].sqrt() / (1 + seconds / 1800).sqrt(),
    ).filter(keep)
    return (
        votes.group_by("qid", "peer", "item_id")
        .agg(pl.col("value").max(), pl.col("overlap").max())
        .group_by("qid", "item_id")
        .agg(peers=pl.len(), shared=pl.col("overlap").max(),
             peer_score=pl.col("value").sum().round(6).cast(pl.Float32),
             best_peer=pl.col("value").max().cast(pl.Float32))
        .sort(["qid", "peer_score", "item_id"], descending=[False, True, False])
        .with_columns(peer_rank=pl.col("item_id").cum_count().over("qid"))
        .filter(pl.col("peer_rank") <= 120)
    )


def build(name):
    folder = WORK / name
    start = cutoff() if name == "final" else WINDOWS[name] * HOUR
    q = pl.read_parquet(folder / "queries.parquet").with_row_index("qid")
    keys = signatures(q, pl.read_parquet(folder / "recent.parquet"))
    history = (
        events().filter(
            (pl.col("action") == 1) & pl.col("ts").is_between(start - 10 * DAY, start, closed="left")
        )
        .select("item_id", *SHOPPER, "ts").drop_nulls()
        .collect(engine="streaming").sort(*SHOPPER, "ts", "item_id").with_row_index("idx")
    )
    index = visitors(history, keys, start)
    print(name, "Покупатели по опорам", len(index), flush=True)
    results = []
    for batch in q.iter_slices(1500):
        inputs = keys.filter(pl.col("qid").is_between(batch["qid"].min(), batch["qid"].max()))
        relevant = index.filter(pl.col("item_id").is_in(inputs["item_id"].unique().implode()))
        results.append(suggest(inputs, relevant, history))
    out = pl.concat(results)
    out.write_parquet(folder / "peers.parquet")
    print(name, "Предложено", len(out), flush=True)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        build(split)
