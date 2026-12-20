from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from src.data import check_inputs, events
from src.settings import SEED, WORK


def split_history(key, folder, parts=32):
    folder.mkdir(parents=True, exist_ok=True)
    # Сначала пишем части на диск. В памяти сортируем только одну часть.
    with TemporaryDirectory(dir=folder) as temp:
        target = pl.PartitionByKey(
            temp, by={"bucket": pl.col(key).hash(seed=SEED) % parts}, include_key=False
        )
        events().sink_parquet(target, mkdir=True, compression="lz4")
        paths = sorted(Path(temp).rglob("*.parquet"))
        for i, path in enumerate(paths):
            chunk = pl.read_parquet(path).sort([key, "ts"], maintain_order=True)
            chunk.write_parquet(folder / f"{i:03}.parquet", compression_level=1)
            path.unlink()

    for old in folder.glob("*.parquet"):
        if old.stem.isdigit() and int(old.stem) >= len(paths):
            old.unlink()


if __name__ == "__main__":
    check_inputs()
    # Для переходов нужна полная история пользователя, для счётчиков — объявления.
    split_history("user_id", WORK / "users")
    split_history("item_id", WORK / "items")
