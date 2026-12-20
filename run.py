import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    print(f"\n{script}", flush=True)
    start = time.monotonic()
    subprocess.run([sys.executable, "-u", script, *args], cwd=ROOT, check=True)
    print(f"Время: {time.monotonic() - start:.1f} с", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="Обучить модель заново")
    args = parser.parse_args()
    os.environ.update(POLARS_MAX_THREADS="6", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4")

    # Отдельные процессы освобождают память между крупными проходами по истории.
    run("prepare.py")
    model = "model.cbm"
    if args.retrain:
        run("train.py")
        run("valid.py")
        run("test.py")
        model = "artifacts/model.cbm"
    run("predict.py", "--model", model, "--reference")
