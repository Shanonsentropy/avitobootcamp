"""Общий пул из графов, регионального спроса и личной истории."""
import polars as pl

from src.data import events, cutoff
from src.settings import SEGMENT, HOUR, WORK
from src.retrieval import popular, neighbors, rank_by
from .graph import seeds
from .splits import WINDOWS

KEY = ["qid", "item_id"]
RANKS = ["pop_rank", "local_rank", "hot_rank", "pair_rank", "norm_rank",
         "co_rank", "context_rank", "user_rank", "peer_rank", "rising_rank"]
FEATURES = [
    "views", "day", "likes", "messages", "age", "half_hour", "two_hours", "six_hours",
    "intent", "velocity", "growth", "same_loc", "anchor_views", "anchor_age", "user_size",
    "score_sum", "freq", "buyers", "distance", "pair_age", "norm",
    "support", "fast", "forward", "back", "together", "fresh", "strength", "co_age",
    "co_score", "cosine", "p_next", "p_back", "votes", "best", "context", "last_seed",
    "hours", "repeats", "favorite", "recent", "anchor_hours", "anchor_repeats",
    "prior_size", "session_size", "last_hours", "loc_count", "loc_share",
    "peers", "best_peer", "shared", "peer_score", "peer_lift", "support_share",
    "votes_share", "mean_views", "demand_ratio", "recent_like", "hours_from_last",
    "sources", "rrf", *RANKS,
]


def momentum(start):
    # Недельная популярность запаздывает у недавно появившихся объявлений.
    recent = (
        events().filter(
            (pl.col("action") == 1) & pl.col("ts").is_between(start - 6 * HOUR, start, closed="left")
        ).select("item_id", "user_id", "ts").collect(engine="streaming")
    )
    return recent.group_by("item_id", "user_id").agg(pl.col("ts").max()).group_by("item_id").agg(
        half_hour=(pl.col("ts") >= start - HOUR // 2).sum(),
        two_hours=(pl.col("ts") >= start - 2 * HOUR).sum(),
        six_hours=pl.len(),
    )


def hot_list(items):
    current = items.filter(pl.col("six_hours") > 0).select(
        "item_id", *SEGMENT, "pos",
        hot=(4 * pl.col("half_hour") + 2 * pl.col("two_hours") + pl.col("six_hours"))
            / (pl.col("day") + 5).sqrt(),
    )
    ranked = rank_by(current, SEGMENT, ["hot"], "hot_rank")
    return ranked.filter(pl.col("hot_rank") <= 180).select(*SEGMENT, "pos", "hot_rank")


def rising_list(items):
    keys = [*SEGMENT, "loc"]
    rows = items.filter(pl.col("day") > 0).select(
        "item_id", *keys, "pos",
        rising=(pl.col("day") + 2 * pl.col("six_hours") + pl.col("likes") * 0.3)
               / ((pl.col("views") + 1).sqrt() * (pl.col("age") + 2).pow(.35)),
    )
    ranked = rank_by(rows, keys, ["rising"], "rising_rank")
    return ranked.filter(pl.col("rising_rank") <= 120).select(*keys, "pos", "rising_rank")


def context_candidates(starts, co):
    # Несколько разных недавних опор могут предложить один и тот же товар.
    context = (
        starts.join(co, on="seed").group_by("qid", "pos")
        .agg(
            votes=pl.len(),
            best=(pl.col("co_score") * pl.col("affinity")).max(),
            context=(pl.col("affinity").cast(pl.Float64) / (5 + pl.col("co_rank"))).sum().round(7),
            last_seed=pl.col("affinity").max(),
        )
        .sort(["qid", "context", "pos"], descending=[False, True, False])
        .with_columns(context_rank=pl.col("context").rank("dense", descending=True).over("qid"))
    )
    return context


def assemble(pool, attrs, batch, contacts, prior):
    rows = pool.hstack(attrs[pool["pos"]]).drop("pos")
    active = rows.join(batch, on=["qid", *SEGMENT]).filter(pl.col("item_id") != pl.col("anchor"))
    active = active.join(contacts, on=["user_id", "item_id"], how="anti")
    location = prior.group_by("qid", "item_loc").len(name="loc_count")
    active = active.join(location, on=["qid", "item_loc"], how="left")
    # Места источников и отдельные признаки остаются доступны обеим моделям.
    weights = [0.5, 0.65, 0.7, 1.2, 0.65, 1.8, 1.25, 1.8, 1.4, 0.55]
    score = sum((w / (pl.col(r) + 10)).fill_null(0) for w, r in zip(weights, RANKS))
    active = active.with_columns(
        sources=pl.sum_horizontal([pl.col(r).is_not_null().cast(pl.UInt8) for r in RANKS]),
        same_loc=pl.col("loc") == pl.col("item_loc"),
        loc_share=pl.col("loc_count") / (1 + pl.col("prior_size")),
        intent=(pl.col("messages") + 1) / (pl.col("views") + 20),
        velocity=(pl.col("day") + 1) / (pl.col("views") + 7),
        growth=(pl.col("two_hours") + 1) / (pl.col("day") + 5),
        cosine=pl.col("support") / ((pl.col("views") + 1.) * (pl.col("anchor_views") + 1.)).sqrt(),
        p_next=pl.col("forward") / (pl.col("anchor_views") + 2),
        p_back=pl.col("back") / (pl.col("views") + 2),
        peer_lift=pl.col("peer_score") / (pl.col("views") + 3).sqrt(),
        support_share=pl.col("support") / (pl.col("anchor_views") + 1),
        votes_share=pl.col("votes") / (pl.col("prior_size") + 1),
        demand_ratio=(pl.col("views") + 1.) / (pl.col("mean_views") + 1.),
        hours_from_last=pl.col("hours") - pl.col("last_hours"),
        rrf=score,
    )
    return active.select(*KEY, pl.col(FEATURES).cast(pl.Float32).fill_null(-1))


def pools(name, size=1200):
    folder = WORK / name
    start = cutoff() if name == "final" else WINDOWS[name] * HOUR
    items = (
        pl.read_parquet(folder / "items.parquet")
        .join(momentum(start), on="item_id", how="left")
        .with_columns(pl.col("half_hour", "two_hours", "six_hours").fill_null(0))
        .with_row_index("pos")
    )
    queries = pl.read_parquet(folder / "queries.parquet").with_row_index("qid")
    popular_region = popular(items)
    popular_local = popular(items, local=True)
    trending = hot_list(items)
    rising = rising_list(items)
    graph = neighbors(pl.read_parquet(folder / "edges.parquet"), items)
    prior = (
        pl.read_parquet(folder / "recent.parquet")
        .join(items.select("item_id", "pos", "views", item_loc="loc"), on="item_id")
    )
    peers = pl.read_parquet(folder / "peers.parquet").join(
        items.select("item_id", "pos"), on="item_id"
    ).drop("item_id")
    summary = prior.group_by("qid").agg(
        mean_views=pl.col("views").mean(),
        recent_like=pl.col("favorite").sum(),
        prior_size=pl.len(), session_size=(pl.col("hours") < 1).sum(),
        last_hours=pl.col("hours").min(),
        anchor_hours=pl.col("hours").filter(pl.col("item_id") == pl.col("anchor")).min(),
        anchor_repeats=pl.col("repeats").filter(pl.col("item_id") == pl.col("anchor")).sum(),
    )
    queries = (
        queries.join(summary, on="qid", how="left", maintain_order="left")
        .join(items.select(anchor="item_id", anchor_age="age"), on="anchor",
              how="left", maintain_order="left")
    )
    starts = seeds(prior)
    co = pl.read_parquet(folder / "co.parquet").join(items.select("item_id", "pos"), on="item_id")
    context = co.filter(pl.col("co_rank") <= 45).select("pos", "co_rank", "co_score", seed="anchor")
    co = co.filter(pl.col("anchor").is_in(queries["anchor"].unique().implode())).drop("item_id")
    contacts = pl.read_parquet(folder / "contacts.parquet")
    attrs = items.drop("pos").rename({"loc": "item_loc"})
    del items

    keys = ["qid", "pos"]
    for batch in queries.iter_slices(size):
        mask = pl.col("qid").is_between(batch["qid"].min(), batch["qid"].max())
        history = prior.filter(mask)
        seeds_batch = starts.filter(mask)
        ctx = context.filter(pl.col("seed").is_in(seeds_batch["seed"].unique().implode()))
        only = pl.col("anchor").is_in(batch["anchor"].unique().implode())
        q = batch.select("qid", "anchor", *SEGMENT, "loc")
        parts = [
            q.join(popular_region, on=SEGMENT).select(*keys, "pop_rank"),
            q.join(popular_local, on=[*SEGMENT, "loc"]).select(*keys, "local_rank"),
            q.join(trending, on=SEGMENT).select(*keys, "hot_rank"),
            q.join(graph.filter(only), on=["anchor", *SEGMENT]).drop("anchor", *SEGMENT, "loc"),
            q.select("qid", "anchor").join(co.filter(only), on="anchor").drop("anchor"),
            history.select(*keys, "hours", "repeats", "favorite", "recent", "user_rank"),
            context_candidates(seeds_batch, ctx),
            peers.filter(mask),
            q.join(rising, on=[*SEGMENT, "loc"]).select(*keys, "rising_rank"),
        ]
        rows = pl.concat(parts, how="diagonal").group_by(keys).max()
        yield batch, assemble(rows, attrs, batch, contacts, history)
