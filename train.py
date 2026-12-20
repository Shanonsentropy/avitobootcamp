"""Обучение четырёх вариантов CatBoostRanker на кандидатах из поиска."""
import json

import polars as pl
from catboost import CatBoostRanker

from src.metrics import evaluate, summary
from src.ranking import make_pool, rerank, load_model
from src.settings import SEED, TRAIN
from advanced.retrieve import FEATURES
from advanced.splits import ROOT, truth


def fit(train, valid, depth, loss, iterations=130, init=None):
    model = CatBoostRanker(
        loss_function=loss, learning_rate=.09 if init is None else .045,
        iterations=iterations, depth=depth, eval_metric="NDCG:top=10;type=Base",
        thread_count=6, random_seed=SEED, verbose=False, allow_writing_files=False,
    )
    model.fit(
        train, eval_set=valid, early_stopping_rounds=18, use_best_model=True, init_model=init,
    )
    return model


def train_models():
    fields = [*FEATURES, "rank", "search_score"]
    splits = [pl.read_parquet(ROOT / f"{part}.parquet") for part in TRAIN]
    dev = pl.read_parquet(ROOT / "valid.parquet")
    queries, labels = truth("valid")
    training = make_pool(pl.concat(splits), fields)
    valid = make_pool(dev, fields)
    print("Обучающих строк", training.num_row(), "признаков", training.num_col(), flush=True)
    records = []
    trials = [
        ("softmax", 6, "QuerySoftMax"),
        ("pair", 7, "PairLogit:max_pairs=60"),
        ("continue", 7, "PairLogit:max_pairs=60"),
        ("yeti", 6, "YetiRank:mode=NDCG;top=10;permutations=3"),
    ]
    for name, depth, loss in trials:
        if name == "continue":
            # Второй проход получает только самый свежий train. Validation остаётся вне fit.
            first = fit(make_pool(pl.concat(splits[:2]), fields), valid, depth, loss, 75)
            model = fit(make_pool(splits[2], fields), valid, depth, loss, 55, first)
        else:
            model = fit(training, valid, depth, loss)
        model.save_model(str(ROOT / f"{name}.cbm"))
        result = summary(evaluate(queries, labels, rerank(model, dev)))
        records.append(dict(name=name, loss=loss, depth=depth, trees=model.tree_count_, **result))
        print(records[-1], flush=True)
        pl.DataFrame(records).write_csv(ROOT / "rank_valid.csv")

    best = max(records, key=lambda row: row["ndcg10"])
    (ROOT / "choice.json").write_text(json.dumps(best, indent=2))
    model = load_model(ROOT / f"{best['name']}.cbm")
    importance = model.get_feature_importance(type="PredictionValuesChange", thread_count=4)
    pl.DataFrame({"name": fields, "importance": importance}).sort(
        "importance", descending=True
    ).write_csv(ROOT / "rank_importance.csv")


if __name__ == "__main__":
    train_models()
