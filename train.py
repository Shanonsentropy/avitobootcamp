import polars as pl

from src.dataset import build_split
from src.ranking import BASE, FEATURES, attach, features, fit, sample
from src.retrieval import batches, retrieve
from src.settings import TRAIN, VALID, WORK

TRIALS = [
    ("base", BASE, 5, "QuerySoftMax"),
    ("personal", FEATURES, 5, "QuerySoftMax"),
    ("deeper", FEATURES, 7, "QuerySoftMax"),
    ("pairwise", FEATURES, 6, "PairLogit:max_pairs=40"),
]


def examples(folder, training):
    labels = pl.read_parquet(folder / "labels.parquet")
    parts = []
    for _, pool, personal in batches(folder):
        rows = features(retrieve(pool), personal)
        labeled = attach(rows, labels)
        parts.append(sample(labeled) if training else labeled)
    return pl.concat(parts)


def train():
    splits = []
    for name, start in TRAIN.items():
        folder = build_split(name, start, percent=3)
        splits.append(examples(folder, training=True))

    data = pl.concat(splits)
    valid = examples(build_split("valid", VALID), training=False)
    valid.write_parquet(WORK / "valid" / "candidates.parquet")
    for name, columns, depth, loss in TRIALS:
        model = fit(data, valid, columns, depth, loss)
        model.save_model(str(WORK / f"{name}.cbm"))
        print(f"{name}: {model.tree_count_} деревьев", flush=True)


if __name__ == "__main__":
    train()
