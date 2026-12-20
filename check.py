import argparse
import hashlib
from filecmp import cmp

import polars as pl

from src.data import catalog, check_requests, requests
from src.output import USER_ITEM, messages, remaining
from src.settings import KEY, ROOT, SEGMENT


def read_answer(path, queries):
    with path.open("rb") as stream:
        if stream.readline() != b"request_id,item_ids\n":
            raise ValueError(f"{path.name}: неверный заголовок")

    frame = pl.read_csv(path, infer_schema=False, missing_utf8_is_empty_string=True, encoding="utf8")
    if not frame["request_id"].equals(queries["request_id"]):
        raise ValueError(f"{path.name}: проверьте состав и порядок запросов")
    pattern = r"^(?:-?[0-9]+(?: -?[0-9]+){0,9})?$"
    if not frame["item_ids"].str.contains(pattern).all():
        raise ValueError(f"{path.name}: неверный формат списка ID")
    return frame


def check_rows(frame, queries, items, banned):
    anchors = queries.join(items, left_on="anchor", right_on="item_id", how="left", validate="m:1")
    if anchors["region"].null_count():
        raise ValueError("Опора вне каталога или без региона")

    rows = (
        frame.filter(pl.col("item_ids") != "")
        .select("request_id", item_id=pl.col("item_ids").str.split(" "))
        .explode("item_id")
        .with_columns(pl.col("item_id").cast(items.schema["item_id"]))
        .join(anchors, on="request_id")
    )
    if rows.select(pl.struct(KEY).is_duplicated().any()).item():
        raise ValueError("Повтор объявления в выдаче")
    if rows.filter(pl.col("item_id") == pl.col("anchor")).height:
        raise ValueError("В выдачу попала опора")
    if rows.join(items, on=["item_id", *SEGMENT], how="anti").height:
        raise ValueError("Неизвестный ID или другой регион либо микрокатегория")
    if rows.join(banned, on=USER_ITEM, how="semi").height:
        raise ValueError("Покупатель уже писал продавцу по этому объявлению")
    if remaining(anchors, rows, items, banned).height:
        raise ValueError("Короткий список можно дополнить")


def check(folder, reference=False):
    small, queries = requests(), requests(extra=True)
    check_requests(small, queries)
    if (folder / "answer.csv").stat().st_size > 5_000_000:
        raise ValueError("Превышен лимит 5 МБ")
    main = read_answer(folder / "answer.csv", small)
    extra = read_answer(folder / "answer_extra.csv", queries)
    alias = folder / "answer.csv_extra"
    if alias.exists() and not cmp(alias, folder / "answer_extra.csv", shallow=False):
        raise ValueError("answer.csv_extra отличается от answer_extra.csv")
    if main.join(extra, on=main.columns, how="anti").height:
        raise ValueError("Не совпадают ответы на общие запросы")

    items = catalog().select("item_id", *SEGMENT).drop_nulls()
    check_rows(extra, queries, items, messages())
    for name, frame in [("answer.csv", main), ("answer_extra.csv", extra)]:
        short = (frame["item_ids"].str.count_matches(r"-?[0-9]+") < 10).sum()
        print(f"{name}: {len(frame)} строк, коротких списков {short}")
    if reference:
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            expected, name = line.split()
            with (folder / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"{name}: контрольная сумма отличается, получено {actual}")
        print("Контрольные суммы обоих файлов совпали")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true", help="Сверить файлы с эталонной выгрузкой")
    check(ROOT, parser.parse_args().reference)
