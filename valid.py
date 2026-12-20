"""Ожидаемый вклад карточки в NDCG и ансамбль на тех же Top-100."""
import json

import polars as pl
from catboost import CatBoostClassifier

from src.metrics import dcg, evaluate, summary
from src.settings import SEED, TRAIN, WORK
from advanced.blend import load_rankers, order, scores
from advanced.retrieve import FEATURES
from advanced.splits import ROOT, truth


def target(rows, labels):
    # IDCG строится из полной разметки, в том числе из пропущенных поиском целей.
    ideal = (
        labels.sort(["request_id", "gain", "item_id"], descending=[False, True, False])
        .with_columns(pos=pl.col("item_id").cum_count().over("request_id"))
        .group_by("request_id").agg(idcg=dcg("pos"))
    )
    return rows.join(ideal, on="request_id", how="left", maintain_order="left").select(
        (pl.col("gain") / pl.col("idcg")).fill_null(0)
    ).to_series().to_numpy()


def normalized_loss(dev, labels):
    train = pl.concat([pl.read_parquet(ROOT / f"{name}.parquet") for name in TRAIN])
    y = pl.concat([pl.read_parquet(WORK / name / "labels.parquet") for name in TRAIN])
    fields = [*FEATURES, "rank", "search_score"]
    model = CatBoostClassifier(
        loss_function="CrossEntropy", depth=7, learning_rate=.10, iterations=160,
        thread_count=6, random_seed=SEED, verbose=False, allow_writing_files=False,
    )
    model.fit(
        train.select(fields).to_numpy(order="c"), target(train, y),
        eval_set=(dev.select(fields).to_numpy(order="c"), target(dev, labels)),
        early_stopping_rounds=18, use_best_model=True,
    )
    model.set_feature_names(fields)
    model.save_model(str(ROOT / "normalized.cbm"))
    return model


def choose():
    queries, labels = truth("valid")
    valid = pl.read_parquet(ROOT / "valid.parquet")
    model = normalized_loss(valid, labels)
    print("CrossEntropy, деревьев", model.tree_count_)
    names = ["softmax", "pair", "continue", "yeti", "normalized"]
    raw = scores(valid, load_rankers(ROOT, names))
    trials = [[n] for n in names] + [names[:4], names, ["softmax", "continue", "normalized"]]
    results = []
    for trial in trials:
        metrics = summary(evaluate(queries, labels, order(raw, trial)))
        results.append(dict(models=trial, **metrics))
        print("+".join(trial), metrics["ndcg10"], flush=True)
    choice = max(results, key=lambda row: row["ndcg10"])
    (ROOT / "blend.json").write_text(json.dumps(results, indent=2))
    (ROOT / "selection.json").write_text(json.dumps(choice, indent=2))


if __name__ == "__main__":
    choose()
