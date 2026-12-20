import polars as pl
from catboost import CatBoostRanker, Pool

from .retrieval import WEIGHTS
from .settings import KEY, SEED

BASE = [
    "views", "day", "likes", "messages", "age", "intent", "velocity", "anchor_views",
    "same_loc", "score_sum", "freq", "buyers", "distance", "pair_age", "norm",
    *WEIGHTS, "sources", "score", "rank",
]
FEATURES = BASE + ["seen", "liked", "gap", "user_size"]


def features(candidates, personal):
    sources = [pl.col(name).is_not_null().cast(pl.UInt8) for name in WEIGHTS]
    return (
        candidates.join(personal, on=["user_id", "item_id"], how="left")
        .with_columns(
            same_loc=pl.col("loc") == pl.col("item_loc"),
            intent=(pl.col("messages") + 1) / (pl.col("views") + 20),
            velocity=(pl.col("day") + 1) / (pl.col("views") + 7),
            sources=pl.sum_horizontal(sources),
        )
        .select(*KEY, pl.col(FEATURES).cast(pl.Float32).fill_null(-1))
    )


def attach(rows, labels):
    return rows.join(labels, on=KEY, how="left", validate="1:1").with_columns(
        pl.col("gain").fill_null(0)
    )


def sample(rows, hard=20, random=10):
    positives = rows.filter(pl.col("gain") > 0)
    negatives = (
        rows.filter(pl.col("gain") == 0)
        .sort("request_id", "rank", "item_id")
        .with_columns(i=pl.col("item_id").cum_count().over("request_id"))
    )
    difficult = negatives.filter(pl.col("i") <= hard).drop("i")
    # Хеш пары позволяет повторить выбор из хвоста при другом размере пакета.
    tail = (
        negatives.filter(pl.col("i") > hard)
        .with_columns(u=pl.struct(KEY).hash(seed=SEED))
        .sort("request_id", "u", "item_id")
        .filter(pl.col("item_id").cum_count().over("request_id") <= random)
        .drop("i", "u")
    )
    return pl.concat([positives, difficult, tail]).sort("request_id", "rank")


def make_pool(rows, columns):
    # От одинаковых меток внутри запроса нет пар для сравнения.
    gain = pl.col("gain")
    useful = gain.max().over("request_id") != gain.min().over("request_id")
    ordered = rows.filter(useful).sort("request_id", "rank")
    return Pool(
        ordered.select(columns).to_numpy(order="c"),
        ordered["gain"].to_numpy(),
        group_id=ordered["request_id"].rle_id().to_numpy(),
        feature_names=columns,
        thread_count=4,
    )


def fit(train, valid, columns, depth, loss):
    model = CatBoostRanker(
        loss_function=loss,
        eval_metric="NDCG:top=10;type=Base",
        iterations=90,
        depth=depth,
        learning_rate=0.11,
        random_seed=SEED,
        thread_count=6,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(
        make_pool(train, columns),
        eval_set=make_pool(valid, columns),
        early_stopping_rounds=16,
        use_best_model=True,
    )
    return model


def load_model(path):
    model = CatBoostRanker()
    model.load_model(str(path))
    return model


def rerank(model, rows):
    if rows.is_empty():
        return rows.select(*KEY, "rank")
    matrix = rows.select(model.feature_names_).to_numpy(order="c")
    scores = model.predict(matrix, thread_count=4)
    # При одинаковом прогнозе сохраняем исходный порядок поиска.
    return (
        rows.select(*KEY, "rank").with_columns(pred=pl.Series(scores))
        .sort(["request_id", "pred", "rank"], descending=[False, True, False])
        .with_columns(rank=pl.col("item_id").cum_count().over("request_id"))
        .drop("pred")
    )
