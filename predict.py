import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from check import check
from src.data import cutoff, requests
from src.dataset import build_split
from src.output import complete, messages, serialize, top_ten
from src.ranking import features, load_model, rerank
from src.retrieval import batches, retrieve
from src.settings import ROOT, SEGMENT


def predict(model_path):
    model = load_model(model_path)
    folder = build_split("final")
    # Старые контакты уже исключены в поиске. По условиям сдачи перед записью
    # дополнительно убираем сообщения из оставшейся части выданной истории.
    later = messages(since=cutoff())
    parts = []
    for i, (batch, pool, personal) in enumerate(batches(folder), start=1):
        candidates = retrieve(pool)
        order = rerank(model, features(candidates, personal))
        parts.append(top_ten(order, batch, later))
        if i % 30 == 0:
            print(f"Обработано пакетов: {i}", flush=True)

    queries = pl.read_parquet(folder / "queries.parquet")
    items = pl.read_parquet(folder / "items.parquet", columns=["item_id", *SEGMENT, "day", "views"])
    rows = complete(queries, pl.concat(parts), items, messages())
    return serialize(queries, rows)


def save(extra, reference):
    main = requests().select("request_id").join(extra, on="request_id", maintain_order="left")
    # Сначала проверяем оба новых файла, чтобы не потерять предыдущую выгрузку.
    with TemporaryDirectory(dir=ROOT) as temp:
        folder = Path(temp)
        main.write_csv(folder / "answer.csv", quote_style="never")
        extra.write_csv(folder / "answer_extra.csv", quote_style="never")
        check(folder, reference)
        for name in ("answer.csv", "answer_extra.csv"):
            (folder / name).replace(ROOT / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "model.cbm")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    save(predict(args.model), args.reference)
