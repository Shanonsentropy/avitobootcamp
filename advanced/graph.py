"""Двунаправленные связи по совместным просмотрам и недавние интересы покупателя."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from src.settings import SEGMENT, DAY, HOUR, WORK
from src.data import cutoff
from .splits import WINDOWS

PAIR = ["anchor", "item_id"]
SHOPPER = ["user_id", *SEGMENT]


def history_for_queries(queries, history, limit=80):
    """Последние события в том же сегменте, доступные до запроса."""
    history = history.sort(*SHOPPER, "ts", "item_id", "action").with_row_index("idx")
    ends = (
        queries.sort(*SHOPPER, "t")
        .join_asof(
            history.select(*SHOPPER, "ts", "idx"), by=SHOPPER,
            left_on="t", right_on="ts", allow_exact_matches=False, check_sortedness=False,
        )
        .drop_nulls("idx")
    )
    end = pl.col("idx").cast(pl.Int64) + 1
    expanded = ends.select(
        "qid", *SHOPPER, "t", "anchor",
        idx=pl.int_ranges((end - limit).clip(lower_bound=0), end),
    ).explode("idx")
    values = history[expanded["idx"]]
    valid = (values["ts"] < expanded["t"]) & (values["ts"] >= expanded["t"] - 21 * DAY)
    for col in SHOPPER:
        valid &= values[col] == expanded[col]
    recent = expanded.select("qid", "t", "anchor").with_columns(
        values["item_id"], values["action"], values["ts"], values["loc"]
    ).filter(valid)
    return (
        recent.group_by("qid", "anchor", "item_id")
        .agg(
            hours=((pl.col("t") - pl.col("ts")).min() / HOUR).cast(pl.Float32),
            repeats=(pl.col("action") == 1).sum(),
            favorite=(pl.col("action") == 2).any(),
            recent=((pl.col("t") - pl.col("ts")) < HOUR).sum(),
            last_seen=pl.col("ts").max(),
        )
        .sort(["qid", "hours", "favorite", "item_id"], descending=[False, False, True, False])
        .with_columns(user_rank=pl.col("item_id").cum_count().over("qid"))
    )


def user_history(folder, queries, start):
    rows = []
    users = queries["user_id"].unique()
    # Срез заканчивается позже последнего запроса. Для каждой строки нужен
    # свой строгий предел ts < t, даже если запросы пользователя одновременны.
    stop = start if folder.name == "frozen" else start + 6 * HOUR
    log = (
        pl.scan_parquet(WORK / "users/*.parquet")
        .filter(
            pl.col("ts").is_between(start - 21 * DAY, stop, closed="left")
            & pl.col("user_id").is_in(users.implode())
        )
        .collect(engine="streaming")
    )
    # Разбиваем по покупателю и здесь, чтобы не разворачивать сразу 40 млн строк.
    for i in range(8):
        mask = pl.col("user_id").hash(seed=42) % 8 == i
        part = history_for_queries(queries.filter(mask), log.filter(mask))
        rows.append(part)
    recent = pl.concat(rows)
    recent.write_parquet(folder / "recent.parquet")
    return recent


def seeds(prior, count=5):
    return (
        prior.filter(pl.col("anchor") != pl.col("item_id"))
        .sort("qid", "user_rank")
        .filter(pl.col("item_id").cum_count().over("qid") <= count)
        .select(
            "qid", seed="item_id",
            affinity=(1 + 0.6 * pl.col("favorite")) /
                     ((1 + pl.col("hours").log1p()) * pl.col("user_rank").sqrt()),
        )
    )


def cooccurrences(log, anchors, start, radius=12):
    # Равные времена дают совместную встречаемость без направления.
    views = (
        log.filter(
            (pl.col("action") == 1)
            & pl.col("ts").is_between(start - 14 * DAY, start, closed="left")
        )
        .select(*SHOPPER, "ts", "item_id")
        .sort(*SHOPPER, "ts", "item_id")
        .unique(maintain_order=True)
    )
    match = views["item_id"].is_in(anchors.implode()).to_numpy()
    source = np.flatnonzero(match).astype("int32")
    ts = views["ts"].to_numpy()
    items = views["item_id"].to_numpy()
    owners = views["user_id"].to_numpy()
    groups = views.select(pl.struct(SHOPPER).rle_id()).to_series().to_numpy()
    steps = []
    for offset in range(-radius, radius + 1):
        if not offset:
            continue
        left = source[(source + offset >= 0) & (source + offset < len(views))]
        right = left + offset
        diff = ts[right] - ts[left]
        valid = (
            (groups[left] == groups[right]) & (items[left] != items[right])
            & (np.abs(diff) <= 3 * HOUR)
        )
        left, right, diff = left[valid], right[valid], diff[valid]
        steps.append(pl.DataFrame({
            "user_id": owners[left], "anchor": items[left], "item_id": items[right],
            "seconds": np.abs(diff) / 1_000_000,
            "forward": diff > 0, "back": diff < 0, "latest": np.maximum(ts[left], ts[right]),
        }))

    # Один покупатель голосует за пару один раз, даже если открывал её много раз.
    return (
        pl.concat(steps).group_by("user_id", *PAIR)
        .agg(pl.col("seconds").min(), pl.col("forward", "back").any(), pl.col("latest").max())
        .group_by(PAIR)
        .agg(
            support=pl.len(),
            fast=(pl.col("seconds") <= 120).sum(),
            forward=pl.col("forward").sum(),
            back=pl.col("back").sum(),
            together=(pl.col("seconds") == 0).sum(),
            fresh=(pl.col("latest") >= start - DAY).sum(),
            last=pl.col("latest").max(),
            strength=(1 / (1 + pl.col("seconds") / 90).sqrt()).sum(),
        )
    )


def merge_edges(parts, start):
    rows = (
        parts.group_by(PAIR)
        .agg(pl.col("support", "fast", "forward", "back", "together", "fresh", "strength").sum(),
             pl.col("last").max())
        .with_columns(
            co_age=((start - pl.col("last")) / HOUR).cast(pl.Float32),
            strength=pl.col("strength").round(7).cast(pl.Float32),
        ).drop("last")
    )
    score = pl.col("strength") + 0.15 * pl.col("support") + 0.3 * pl.col("fresh")
    return (
        rows.with_columns(co_score=score.cast(pl.Float32))
        .sort(["anchor", "co_score", "co_age", "item_id"], descending=[False, True, False, False])
        .with_columns(co_rank=pl.col("item_id").cum_count().over("anchor"))
        .filter(pl.col("co_rank") <= 160)
    )


def build(name):
    folder = WORK / name
    start = cutoff() if name == "final" else WINDOWS[name] * HOUR
    queries = pl.read_parquet(folder / "queries.parquet").with_row_index("qid")
    prior = user_history(folder, queries, start)
    anchors = pl.concat([queries["anchor"], seeds(prior)["seed"]]).unique()
    print(name, "Запросы", len(queries), "опоры с контекстом", len(anchors), flush=True)
    del prior

    # Повторно группируем по опоре. Усечение внутри пользовательских
    # разделов могло бы выбросить пары с большим суммарным весом.
    buckets = 32 if name == "final" else 4
    with TemporaryDirectory(dir=folder) as temp:
        for i, path in enumerate(sorted((WORK / "users").glob("*.parquet"))):
            edges = cooccurrences(pl.read_parquet(path), anchors, start)
            pieces = edges.with_columns(bucket=pl.col("anchor").hash(seed=42) % buckets)
            for (bucket,), part in pieces.partition_by("bucket", as_dict=True).items():
                part.drop("bucket").write_parquet(Path(temp) / f"{bucket}_{i}.parquet")
            if i % 8 == 7:
                print(name, "обработано разделов", i + 1, flush=True)
        for key in range(buckets):
            parts = pl.read_parquet(Path(temp) / f"{key}_*.parquet")
            merge_edges(parts, start).write_parquet(Path(temp) / f"result_{key}.parquet")
        pl.scan_parquet(Path(temp) / "result_*.parquet").sink_parquet(folder / "co.parquet")
    print(name, "рёбра", pl.scan_parquet(folder / "co.parquet").select(pl.len()).collect().item())


if __name__ == "__main__":
    for split in sys.argv[1:]:
        build(split)
