"""Полнота пула, потолок при идеальном порядке и разбор потерь поиска."""
import polars as pl

from src.settings import KEY
from src.metrics import evaluate, summary
from .search import oracle
from .retrieve import pools, RANKS
from .splits import ROOT, truth


def coverage(labels, matches):
    denom = labels.group_by("request_id").len(name="n")
    found = matches.group_by("request_id").len(name="found")
    return (
        denom.join(found, on="request_id", how="left")
        .select((pl.col("found").fill_null(0) / pl.col("n")).mean())
        .item()
    )


def compare(name):
    queries, labels = truth(name)
    hits, total = [], 0
    for q, x in pools(name):
        total += len(x)
        rows = x.select("qid", "item_id", *RANKS).join(q.select("qid", "request_id"), on="qid")
        hits.append(rows.join(labels, on=KEY))
    matches = pl.concat(hits)
    summary_rows = []
    for field in RANKS:
        rows = matches.filter(pl.col(field) > 0)
        only = rows.filter(pl.all_horizontal([pl.col(col) < 0 for col in RANKS if col != field]))
        summary_rows.append(dict(source=field, recall_in_source=coverage(labels, rows),
                                 unique_recall=coverage(labels, only)))
    pl.DataFrame(summary_rows).write_csv(ROOT / f"sources_{name}.csv")

    top = pl.read_parquet(ROOT / f"{name}.parquet", columns=KEY + ["rank", "gain"])
    chosen = top.filter(pl.col("gain") > 0)
    curve = []
    for k in (1, 5, 10, 20, 50, 100):
        curve.append({"k": k, "recall": coverage(labels, chosen.filter(pl.col("rank") <= k))})
    pl.DataFrame(curve).write_csv(ROOT / f"curve_{name}.csv")
    result = dict(
        split=name, requests=len(queries), average_size=total/len(queries),
        pool_recall=coverage(labels, matches), recall100=curve[-1]["recall"],
        oracle_pool=summary(evaluate(queries, labels, oracle(matches)))["ndcg10"],
        oracle_100=summary(evaluate(queries, labels, oracle(chosen)))["ndcg10"],
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    pl.DataFrame([compare("valid"), compare("test")]).write_csv(ROOT / "ceilings.csv")
