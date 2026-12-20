import polars as pl

from .settings import ACTIONS, DATA, HOUR, TEST, TRAIN

COLUMNS = {"microcat_id": "cat", "region_id": "region", "location_id": "loc"}


def catalog():
    return pl.read_parquet(DATA / "catalog.parquet").rename(COLUMNS)


def requests(extra=False):
    name = "requests_extra.parquet" if extra else "requests.parquet"
    return pl.read_parquet(DATA / name).rename({
        "anchor_item_id": "anchor",
        "anchor_view_offset_us": "t",
    })


def events():
    return pl.scan_parquet(DATA / "history.parquet").rename(COLUMNS).select(
        "user_id", "item_id", "cat", "region", "loc",
        ts=pl.col("event_time_offset_us").cast(pl.Int64),
        action=pl.col("event_type").replace_strict(ACTIONS, return_dtype=pl.UInt8),
    )


def check_requests(main, extra):
    for frame in (main, extra):
        if frame["request_id"].n_unique() != len(frame):
            raise ValueError("Повторяется request_id")
    if main.join(extra, on=main.columns, how="anti").height:
        raise ValueError("Основные запросы не совпадают с расширенными")


def cutoff():
    main, extra = requests(), requests(extra=True)
    check_requests(main, extra)
    return min(main["t"].min(), extra["t"].min())


def check_inputs():
    for name in ("catalog", "history", "requests", "requests_extra"):
        path = DATA / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Нет {path}. Укажите папку с данными через I2I_DATA.")

    first, last = events().select(
        pl.col("ts").min().alias("first"), pl.col("ts").max().alias("last")
    ).collect().row(0)
    end = (TEST + 6) * HOUR
    if first >= min(TRAIN.values()) * HOUR or last < end or cutoff() < end:
        raise ValueError("Границы обучающих срезов не подходят для этой выгрузки")
