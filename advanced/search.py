"""Обучение поисковой модели и независимая оценка отбора до Top-100."""
import sys

import polars as pl
from catboost import CatBoostClassifier

from src.settings import SEED, WORK, K, KEY
from src.metrics import evaluate, summary
from src.ranking import sample
from .retrieve import pools, FEATURES
from .splits import ROOT


def training_rows(name):
    truth = pl.read_parquet(WORK / name / "labels.parquet")
    chunks = []
    for q, x in pools(name):
        labels = truth.join(q.select("request_id", "qid"), on="request_id").drop("request_id")
        # Оставляем все найденные цели и примерно одну восьмую негативов.
        rows = x.join(labels, on=["qid", "item_id"], how="left")
        keep = (pl.struct("qid", "item_id").hash(seed=SEED) % 8 == 0) | pl.col("gain").is_not_null()
        chunks.append(rows.filter(keep).sort("qid", "item_id"))
    return pl.concat(chunks)


def fit():
    ROOT.mkdir(exist_ok=True, parents=True)
    data = training_rows("search")
    print("Поиск", len(data), "целей", data["gain"].is_not_null().sum(), flush=True)
    model = CatBoostClassifier(
        loss_function="Logloss", iterations=145, depth=7, learning_rate=0.105,
        random_seed=SEED, thread_count=6, verbose=False, allow_writing_files=False,
    )
    model.fit(data.select(FEATURES).to_numpy(order="c"), data["gain"].is_not_null().to_numpy())
    model.set_feature_names(FEATURES)
    model.save_model(str(ROOT / "search.cbm"))
    pl.DataFrame({"name": FEATURES, "importance": model.feature_importances_}).sort(
        "importance", descending=True
    ).write_csv(ROOT / "search_importance.csv")


def load_search():
    model = CatBoostClassifier()
    model.load_model(str(ROOT / "search.cbm"))
    return model


def score(model, rows):
    values = model.predict(
        rows.select(model.feature_names_).to_numpy(order="c"),
        prediction_type="RawFormulaVal", thread_count=6,
    )
    return rows.with_columns(search_score=pl.Series(values).cast(pl.Float32))


def select(rows, by="search_score", k=K):
    return (
        rows.sort(["qid", by, "item_id"], descending=[False, True, False])
        .with_columns(rank=pl.col("item_id").cum_count().over("qid"))
        .filter(pl.col("rank") <= k)
    )


def oracle(hits):
    return (
        hits.sort(["request_id", "gain", "item_id"], descending=[False, True, False])
        .with_columns(rank=pl.col("item_id").cum_count().over("request_id"))
    )


def candidates(name, model):
    # Режим train сокращает только негативы после отбора. Все остальные режимы
    # сохраняют полный Top-100 и реестр запросов, включая пустые выдачи.
    train = name.startswith("train")
    folder = WORK / name
    labels = pl.read_parquet(folder / "labels.parquet")
    queries = pl.read_parquet(folder / "queries.parquet")
    parts, found, combined = [], [], []
    total = 0
    for q, x in pools(name):
        ids = q.select("qid", "request_id")
        x = score(model, x)
        total += len(x)
        if not train:
            all_keys = x.select("qid", "item_id").join(ids, on="qid").select(KEY)
            found.append(all_keys.join(labels, on=KEY))
            combined.append(select(x.select("qid", "item_id", "rrf"), "rrf")
                            .join(ids, on="qid").select(*KEY, "rank"))
        top = select(x).join(ids, on="qid").drop("qid").join(labels, on=KEY, how="left")
        rows = top.with_columns(pl.col("gain").fill_null(0))
        if train:
            rows = sample(rows, hard=25, random=20)
            gain = pl.col("gain")
            rows = rows.filter(gain.max().over("request_id") != gain.min().over("request_id"))
        parts.append(rows)
    data = pl.concat(parts).sort("request_id", "rank")
    data.write_parquet(ROOT / f"{name}.parquet")
    print(name, "Всего в пуле", total, "сохранено", len(data), flush=True)
    if train:
        return

    # Идеальный порядок только для диагностики, он не используется в поиске.
    orders = {
        "rrf": pl.concat(combined),
        "learned": data,
        "oracle_top100": oracle(data.filter(pl.col("gain") > 0)),
        "oracle_pool": oracle(pl.concat(found)),
    }
    metrics = []
    for method, order in orders.items():
        result = summary(evaluate(queries, labels, order))
        if method == "oracle_pool":
            result["recall100"] = None
        metrics.append(dict(method=method, **result))
        print(method, result, flush=True)
    pl.DataFrame(metrics).write_csv(ROOT / f"search_{name}.csv")


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split == "fit":
            fit()
        else:
            candidates(split, load_search())
