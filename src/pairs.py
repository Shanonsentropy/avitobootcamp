import polars as pl

from .settings import DAY, HOUR, WEIGHTS, WORK


def transitions(log, anchors, start, steps=5):
    """Переходы от просмотра к одному из следующих пяти действий покупателя."""
    history = (
        log.filter(pl.col("ts").is_between(start - 7 * DAY, start, closed="left"))
        .sort("user_id", "ts")
        .with_row_index("pos")
        .with_columns(tied=pl.struct("user_id", "ts").is_duplicated())
    )
    # У одновременных действий неизвестен порядок. Они занимают места в окне,
    # но ни одно из них не может быть началом или концом перехода.
    views = history.filter(
        (pl.col("action") == 1) & ~pl.col("tied") & pl.col("item_id").is_in(anchors.implode())
    ).select("pos", "user_id", anchor="item_id", viewed_at="ts")

    pairs = []
    for distance in range(1, steps + 1):
        # Сдвиг по позициям позволяет не копировать всю историю на каждом шаге.
        left = views.filter(pl.col("pos") + distance < len(history))
        right = history[left["pos"] + distance]
        valid = (
            (right["user_id"] == left["user_id"])
            & ~right["tied"]
            & (right["item_id"] != left["anchor"])
            & (right["ts"] - left["viewed_at"]).is_between(1, HOUR)
        )
        step = left.with_columns(
            right["item_id"],
            distance=pl.lit(distance),
            score=right["action"].replace_strict(WEIGHTS) / distance**0.5,
        )
        pairs.append(step.filter(valid))

    # Если после просмотра карточку открыли и добавили в избранное,
    # оставляем одно ребро с максимальным весом и ближайшей дистанцией.
    return pl.concat(pairs).group_by("user_id", "anchor", "viewed_at", "item_id").agg(
        pl.col("score").max(), pl.col("distance").min()
    )


def build_graph(anchors, start):
    parts = []
    for path in sorted((WORK / "users").glob("*.parquet")):
        log = pl.read_parquet(path, columns=["user_id", "item_id", "ts", "action"])
        pairs = transitions(log, anchors, start)
        parts.append(pairs.group_by("anchor", "item_id").agg(
            freq=pl.len(),
            buyers=pl.col("user_id").n_unique(),
            score_sum=pl.col("score").sum(),
            distance_sum=pl.col("distance").sum(),
            last_view=pl.col("viewed_at").max(),
        ))

    # Каждый покупатель целиком в одном разделе, поэтому buyers можно сложить.
    totals = pl.concat(parts).group_by("anchor", "item_id").agg(
        pl.col("freq", "buyers", "score_sum", "distance_sum").sum(),
        pl.col("last_view").max(),
    )
    return totals.with_columns(
        distance=(pl.col("distance_sum") / pl.col("freq")).cast(pl.Float32),
        pair_age=((start - pl.col("last_view")) / HOUR).cast(pl.Float32),
        score_sum=pl.col("score_sum").round(9).cast(pl.Float32),
    ).drop("last_view", "distance_sum")
