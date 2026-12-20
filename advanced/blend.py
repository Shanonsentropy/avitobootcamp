"""Ансамбль ранжировщиков с нормализацией внутри запроса."""
import json

import polars as pl
from catboost import CatBoost

from src.settings import KEY


def load_rankers(folder, names=None):
    if names is None:
        names = json.loads((folder / "selection.json").read_text())["models"]
    models = {}
    for name in names:
        model = CatBoost()
        model.load_model(str(folder / f"{name}.cbm"))
        models[name] = model
    return models


def scores(rows, models):
    result = rows.select(*KEY, "rank")
    if result.is_empty():
        return result.with_columns(*[pl.lit(0.).alias(name) for name in models])
    fields = next(iter(models.values())).feature_names_
    matrix = rows.select(fields).to_numpy(order="c")
    for name, model in models.items():
        if fields != model.feature_names_:
            raise ValueError("Различаются признаки моделей в ансамбле")
        value = model.predict(matrix, prediction_type="RawFormulaVal", thread_count=6)
        result = result.with_columns(pl.Series(name, value))
    return result


def order(rows, names):
    # Нормализация внутри запроса устраняет разницу шкал разных лоссов.
    if len(names) == 1:
        combined = pl.col(names[0])
    else:
        def standardize(col):
            value = pl.col(col)
            std = value.std(ddof=0).over("request_id")
            return (value - value.mean().over("request_id")) / (std + 1e-8)

        combined = sum(standardize(name) for name in names)
    return (
        rows.with_columns(pred=combined)
        .sort(["request_id", "pred", "rank"], descending=[False, True, False])
        .select(*KEY, rank=pl.col("item_id").cum_count().over("request_id"))
    )
