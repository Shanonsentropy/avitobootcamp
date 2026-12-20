import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("I2I_DATA", ROOT / "data")).resolve()
WORK = ROOT / "artifacts"

HOUR = 3_600_000_000  # В исходных файлах время в микросекундах.
DAY = HOUR * 24
SEED = 42
BATCH = 3000
K = 100

SEGMENT = ["cat", "region"]
KEY = ["request_id", "item_id"]
ACTIONS = {"view": 1, "favorite": 2, "first_text_message": 3}
WEIGHTS = {1: 1, 2: 3, 3: 5}

# Начало каждого шестичасового среза относительно даты выгрузки.
TRAIN = {"train1": -36, "train2": -30, "train3": -24}
VALID = -18
TEST = -12
