from shutil import copyfile

import polars as pl

from src.metrics import evaluate, summary
from src.ranking import load_model, rerank
from src.settings import WORK
from train import TRIALS


def select_model():
    folder = WORK / "valid"
    queries = pl.read_parquet(folder / "queries.parquet")
    labels = pl.read_parquet(folder / "labels.parquet")
    candidates = pl.read_parquet(folder / "candidates.parquet")
    records = []
    for name, _, depth, loss in TRIALS:
        model = load_model(WORK / f"{name}.cbm")
        order = rerank(model, candidates)
        scores = summary(evaluate(queries, labels, order))
        records.append(dict(name=name, loss=loss, depth=depth, trees=model.tree_count_, **scores))
        print(f"{name}: NDCG@10 = {scores['ndcg10']:.6f}")

    pl.DataFrame(records).write_csv(WORK / "validation.csv")
    best = max(records, key=lambda row: row["ndcg10"])
    copyfile(WORK / f"{best['name']}.cbm", WORK / "model.cbm")
    print("Выбрана модель", best["name"])


if __name__ == "__main__":
    select_model()
