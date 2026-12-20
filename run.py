"""Запуск из корня проекта через python run.py."""
import argparse
import os
import subprocess
import sys
import time

from src.settings import ROOT


def run(*args):
    print("python", *args, flush=True)
    start = time.monotonic()
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)
    print(f"Время {time.monotonic() - start:.1f} с", flush=True)


def prepare(*names):
    for stage in ("splits", "graph", "peers"):
        run("-m", f"advanced.{stage}", *names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="Заново обучить поиск и ранжирование")
    parser.add_argument("--evaluate", action="store_true", help="Завершить после оценки на local test")
    args = parser.parse_args()
    os.environ.update(POLARS_MAX_THREADS="6", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4")
    run("prepare.py")
    models = "advanced/models"
    if args.retrain or args.evaluate:
        prepare("search", "train1", "train2", "train3", "valid")
        run("-m", "advanced.search", "fit", "valid", "train1", "train2", "train3")
        run("train.py")
        run("valid.py")
        run("-m", "advanced.frozen")
        prepare("test")
        run("-m", "advanced.search", "test")
        run("test.py")
        run("-m", "advanced.diagnostics")
        models = "artifacts/advanced"
    if not args.evaluate:
        prepare("final")
        run("predict.py", "--models", models, "--reference")


if __name__ == "__main__":
    main()
