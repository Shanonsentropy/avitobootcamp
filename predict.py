"""Общая выдача для двух файлов запросов."""
import argparse
import time
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import polars as pl
from catboost import CatBoostClassifier

from check import check
from src.data import cutoff, requests
from src.output import top_ten, complete, messages, serialize
from src.settings import ROOT, SEGMENT, WORK
from advanced.blend import scores, order, load_rankers
from advanced.retrieve import pools
from advanced.search import score, select


def predict(folder):
    search = CatBoostClassifier()
    search.load_model(str(folder / "search.cbm"))
    models = load_rankers(folder)
    later = messages(since=cutoff())
    pieces = []
    start = time.monotonic()
    for i, (q, x) in enumerate(pools("final", size=1800), start=1):
        ids = q.select("qid", "request_id")
        top = select(score(search, x)).join(ids, on="qid")
        ranked = order(scores(top, models), list(models))
        pieces.append(top_ten(ranked, q, later))
        if i == 1 or i % 20 == 0:
            print(f"Пакет {i}, прошло {time.monotonic() - start:.1f} с", flush=True)

    queries = pl.read_parquet(WORK / "final/queries.parquet")
    items = pl.read_parquet(WORK / "final/items.parquet", columns=["item_id", *SEGMENT, "day", "views"])
    rows = complete(queries, pl.concat(pieces), items, messages())
    return serialize(queries, rows)


def save(extra, dest, reference=False):
    main = requests().select("request_id").join(extra, on="request_id", maintain_order="left")
    dest.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        main.write_csv(folder / "answer.csv", quote_style="never")
        extra.write_csv(folder / "answer_extra.csv", quote_style="never")
        copyfile(folder / "answer_extra.csv", folder / "answer.csv_extra")
        check(folder, reference)
        for name in ("answer.csv", "answer_extra.csv", "answer.csv_extra"):
            (folder / name).replace(dest / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=ROOT / "advanced/models")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    save(predict(args.models), ROOT, args.reference)
