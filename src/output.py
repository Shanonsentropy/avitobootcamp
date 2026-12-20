import polars as pl

from .data import events
from .settings import KEY, SEGMENT

USER_ITEM = ["user_id", "item_id"]


def messages(since=None):
    rows = events().filter(pl.col("action") == 3)
    if since is not None:
        rows = rows.filter(pl.col("ts") >= since)
    return rows.select(USER_ITEM).collect(engine="streaming").unique()


def top_ten(ranked, queries, banned):
    return (
        ranked.join(queries.select("request_id", "user_id"), on="request_id")
        .join(banned, on=USER_ITEM, how="anti")
        .sort("request_id", "rank")
        .with_columns(rank=pl.col("item_id").cum_count().over("request_id"))
        .filter(pl.col("rank") <= 10)
        .select(*KEY, "rank")
    )


def remaining(queries, rows, items, banned):
    sizes = rows.group_by("request_id").len(name="size")
    short = (
        queries.join(sizes, on="request_id", how="left")
        .with_columns(pl.col("size").fill_null(0))
        .filter(pl.col("size") < 10)
    )
    # Обходим всю микрокатегорию в регионе только для неполных десяток.
    return (
        short.join(items, on=SEGMENT)
        .filter(pl.col("item_id") != pl.col("anchor"))
        .join(banned, on=USER_ITEM, how="anti")
        .join(rows, on=KEY, how="anti")
    )


def complete(queries, rows, items, banned):
    extra = remaining(queries, rows, items, banned)
    if extra.is_empty():
        return rows
    extra = (
        extra.sort(["request_id", "day", "views", "item_id"], descending=[False, True, True, False])
        .with_columns(rank=pl.col("item_id").cum_count().over("request_id") + pl.col("size"))
        .filter(pl.col("rank") <= 10)
        .select(*KEY, "rank")
    )
    return pl.concat([rows, extra])


def serialize(queries, rows):
    lists = rows.sort("request_id", "rank").group_by("request_id").agg(
        item_ids=pl.col("item_id").cast(pl.String).str.join(" ")
    )
    return (
        queries.select("request_id")
        .join(lists, on="request_id", how="left", maintain_order="left")
        .with_columns(pl.col("item_ids").fill_null(""))
    )
