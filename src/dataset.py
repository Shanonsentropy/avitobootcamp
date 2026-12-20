import polars as pl

from .data import catalog, cutoff, requests
from .pairs import build_graph
from .settings import DAY, HOUR, KEY, SEED, SEGMENT, WEIGHTS, WORK

COUNTERS = ["views", "day", "likes", "messages"]


def item_stats(log, start):
    past = log.filter(pl.col("ts") < start)
    # Исторических снимков каталога нет. Берём последние известные атрибуты,
    # пропуская карточки с противоречивыми значениями в один момент.
    latest = (
        past.filter(pl.col("ts") == pl.col("ts").max().over("item_id"))
        .select("item_id", *SEGMENT, "loc", "ts")
        .unique()
        .filter(~pl.col("item_id").is_duplicated())
        .with_columns(age=((start - pl.col("ts")) / HOUR).cast(pl.Float32))
        .drop("ts")
    )
    # Считаем людей, чтобы повторные открытия одним человеком не раздували спрос.
    actions = (
        past.filter(pl.col("ts") >= start - 7 * DAY)
        .group_by("item_id", "user_id", "action")
        .agg(pl.col("ts").max())
    )
    view = pl.col("action") == 1
    counts = actions.group_by("item_id").agg(
        views=view.sum(),
        day=(view & (pl.col("ts") >= start - DAY)).sum(),
        likes=(pl.col("action") == 2).sum(),
        messages=(pl.col("action") == 3).sum(),
    )
    return latest.join(counts, on="item_id", how="left").with_columns(
        pl.col(COUNTERS).fill_null(0)
    )


def snapshot(start, final):
    stats = pl.concat([
        item_stats(pl.read_parquet(path), start)
        for path in sorted((WORK / "items").glob("*.parquet"))
    ])
    if final:
        stats = catalog().join(stats.select("item_id", *COUNTERS, "age"), on="item_id", how="left")
        stats = stats.with_columns(pl.col(COUNTERS).fill_null(0), pl.col("age").fill_null(1000))
    return stats.drop_nulls(SEGMENT)


def local_queries(log, name, start, end):
    # Для каждого запроса должен целиком наблюдаться следующий час.
    eligible = (pl.col("ts") >= start) & (pl.col("ts") + HOUR < end) & (pl.col("action") == 1)
    return (
        log.filter(eligible)
        .select("user_id", *SEGMENT, "loc", anchor="item_id", t="ts")
        .unique()
        .filter(~pl.struct("user_id", "anchor", "t").is_duplicated())
        .drop_nulls(SEGMENT)
        .sort("user_id", "t", "anchor")
        .with_row_index("n")
        .with_columns(request_id=pl.format(name + "_{}", "n"))
        .drop("n")
    )


def profiles(log, start):
    past = log.filter(pl.col("ts") < start)
    contacts = past.filter(pl.col("action") == 3).select("user_id", "item_id").unique()
    users = past.group_by("user_id").agg(user_size=pl.col("item_id").n_unique())
    personal = past.filter(pl.col("ts") >= start - 7 * DAY).group_by("user_id", "item_id").agg(
        seen=(pl.col("action") == 1).sum(),
        liked=(pl.col("action") == 2).any(),
        gap=((start - pl.col("ts").max()) / HOUR).cast(pl.Float32),
    )
    return contacts, users, personal


def targets(queries, log, items, contacts):
    """Все допустимые цели за час, в том числе те, которые поиск пропустил."""
    actions = log.select("user_id", "item_id", "ts", "action")
    return (
        queries.join(actions, on="user_id")
        .filter(
            (pl.col("ts") > pl.col("t"))
            & (pl.col("ts") <= pl.col("t") + HOUR)
            & (pl.col("item_id") != pl.col("anchor"))
        )
        .join(items.select("item_id", *SEGMENT), on=["item_id", *SEGMENT])
        .join(contacts, on=["user_id", "item_id"], how="anti")
        .group_by(KEY)
        .agg(gain=pl.col("action").replace_strict(WEIGHTS).max())
    )


def build_split(name, start_hour=None, percent=5):
    folder = WORK / name
    folder.mkdir(parents=True, exist_ok=True)
    final = name == "final"
    start = cutoff() if final else start_hour * HOUR
    items = snapshot(start, final)
    items.write_parquet(folder / "items.parquet")

    history = pl.scan_parquet(WORK / "users/*.parquet")
    if final:
        queries = requests(extra=True).join(
            items.select("item_id", *SEGMENT, "loc"),
            left_on="anchor", right_on="item_id", how="left", validate="m:1", maintain_order="left",
        )
        if queries["region"].null_count():
            raise ValueError("Не удалось определить регион опоры")
        buyers = queries["user_id"].unique()
        log = history.filter(
            (pl.col("ts") < start) & pl.col("user_id").is_in(buyers.implode())
        ).collect(engine="streaming")
    else:
        end = start + 6 * HOUR
        # Выборка ограничивает только число запросов. Граф строим по всем покупателям.
        sample = pl.col("user_id").hash(seed=SEED) % 100 < percent
        log = history.filter((pl.col("ts") < end) & sample).collect(engine="streaming")
        queries = local_queries(log, name, start, end)
        log = log.filter(pl.col("user_id").is_in(queries["user_id"].unique().implode()))

    contacts, users, personal = profiles(log, start)
    contacts.write_parquet(folder / "contacts.parquet")
    personal.write_parquet(folder / "personal.parquet")
    anchors = items.select(anchor="item_id", anchor_views="views")
    queries = (
        queries.join(users, on="user_id", how="left", maintain_order="left")
        .join(anchors, on="anchor", how="left", maintain_order="left")
        .with_columns(pl.col("anchor_views", "user_size").fill_null(0))
    )
    queries.write_parquet(folder / "queries.parquet")
    if not final:
        labels = targets(queries, log.filter(pl.col("ts") >= start), items, contacts)
        labels.write_parquet(folder / "labels.parquet")

    del log, items, anchors, personal, contacts
    graph = build_graph(queries["anchor"].unique(), start)
    graph.write_parquet(folder / "edges.parquet")
    print(f"{name}: {len(queries)} запросов, {len(graph)} рёбер", flush=True)
    return folder
