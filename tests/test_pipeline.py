import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from polars.testing import assert_frame_equal

from check import check_rows, read_answer
from src.data import check_requests
from src.dataset import item_stats, local_queries, profiles, targets
from src.metrics import evaluate, summary
from src.output import complete, serialize, top_ten
from src.pairs import transitions
from src.ranking import FEATURES, sample
from src.retrieval import retrieve
from src.settings import HOUR, KEY


def history(*rows):
    return pl.DataFrame(
        rows, orient="row", schema=["user_id", "item_id", "ts", "action"]
    ).with_columns(cat=pl.lit(1), region=pl.lit(1), loc=pl.lit(10))


class HistoryTest(unittest.TestCase):
    def test_strict_cutoff(self):
        old = history((1, 10, -5, 1), (1, 20, -4, 1), (2, 30, -1, 1))
        new = pl.concat([old, history((1, 10, 0, 3), (2, 20, 1, 2))])
        anchors = pl.Series([10, 30])
        for fn in [item_stats, lambda log, t: transitions(log, anchors, t)]:
            assert_frame_equal(fn(old, 0), fn(new, 0), check_row_order=False)
        for before, after in zip(profiles(old, 0), profiles(new, 0)):
            assert_frame_equal(before, after, check_row_order=False)

    def test_repeated_target(self):
        log = history((1, 10, 0, 1), (1, 20, 1, 1), (1, 20, 2, 2), (1, 20, 3, 3))
        pairs = transitions(log, pl.Series([10]), HOUR)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs["distance"][0], 1)
        self.assertAlmostEqual(pairs["score"][0], 5 / math.sqrt(3))

    def test_equal_times_and_other_buyers(self):
        log = history(
            (1, 10, 0, 1), (1, 20, 1, 1), (1, 30, 1, 1),
            (1, 10, 4, 1), (1, -7, 5, 2), (2, 60, 6, 1),
        )
        pairs = transitions(log, pl.Series([10, 20, 30]), HOUR)
        self.assertEqual(pairs.sort("viewed_at").select("item_id", "distance").rows(), [(-7, 4), (-7, 1)])

    def test_target_window_and_contacts(self):
        log = history(
            (1, 40, -1, 3), (1, 10, 0, 1), (1, 20, 0, 1), (1, 40, 1, 1),
            (1, 30, 2, 2), (1, 30, HOUR, 3), (1, 20, HOUR + 1, 1),
        )
        queries = local_queries(log, "test", 0, 2 * HOUR)
        self.assertNotIn(HOUR + 1, queries["t"])
        query = queries.filter(pl.col("anchor") == 10)
        contacts, _, _ = profiles(log, 0)
        items = log.select("item_id", "cat", "region").unique()
        truth = targets(query, log, items, contacts)
        self.assertEqual(truth.select("item_id", "gain").rows(), [(30, 5)])


class RankingTest(unittest.TestCase):
    def test_source_ranks_and_ties(self):
        pool = pl.DataFrame({
            "request_id": ["q"] * 3, "item_id": [12, 11, 13],
            "pop_rank": [1, 2, 3], "local_rank": [None, None, 1],
            "pair_rank": [2, 2, 1], "norm_rank": [None, None, 1],
        })
        self.assertEqual(retrieve(pool, "pair_rank")["item_id"].to_list(), [13, 11, 12])
        self.assertEqual(retrieve(pool, k=1)["item_id"].to_list(), [13])

    def test_sampling_without_replacement(self):
        rows = pl.DataFrame({
            "request_id": ["q"] * 50, "item_id": range(50),
            "rank": range(1, 51), "gain": [0] * 48 + [1, 3],
        })
        selected = sample(rows)
        self.assertEqual(len(selected), 32)
        self.assertEqual(len(selected.unique(KEY)), 32)
        self.assertEqual(selected["rank"][:20].to_list(), list(range(1, 21)))
        self.assertEqual(selected["gain"].sum(), 4)
        assert_frame_equal(selected, sample(rows.reverse()))
        self.assertTrue(set(FEATURES).isdisjoint({"request_id", "user_id", "gain", "item_id"}))

    def test_missed_and_empty(self):
        queries = pl.DataFrame({"request_id": ["a", "b", "c"], "user_id": [1, 1, 2]})
        labels = pl.DataFrame({"request_id": ["a", "a", "b"], "item_id": [10, 20, 30], "gain": [1, 5, 1]})
        top = pl.DataFrame({"request_id": ["a"], "item_id": [10], "rank": [1]})
        scores = summary(evaluate(queries, labels, top))
        self.assertEqual(scores["labeled"], 2)
        self.assertEqual(scores["recall100"], 0.25)
        self.assertAlmostEqual(scores["ndcg10"], 0.5 / (5 + 1 / math.log2(3)))


class OutputTest(unittest.TestCase):
    def test_contact_removal_and_fallback(self):
        queries = pl.DataFrame({"request_id": ["q"], "user_id": [1], "anchor": [10]})
        items = pl.DataFrame({
            "item_id": [10, 20, 30, -7, 50], "cat": [1, 1, 1, 1, 1],
            "region": [1, 1, 1, 1, 2], "day": [9, 8, 7, 6, 5], "views": [9, 8, 7, 6, 5],
        })
        contacts = pl.DataFrame({"user_id": [1], "item_id": [20]})
        ranked = pl.DataFrame({"request_id": ["q", "q"], "item_id": [20, 30], "rank": [1, 2]})
        rows = top_ten(ranked, queries, contacts)
        enriched = queries.with_columns(cat=pl.lit(1, pl.Int64), region=pl.lit(1, pl.Int64))
        answer = serialize(queries, complete(enriched, rows, items, contacts))
        self.assertEqual(answer["item_ids"][0], "30 -7")
        check_rows(answer, queries, items, contacts)
        for invalid in ("10", "20", "30 30", "50", "30", ""):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check_rows(answer.with_columns(item_ids=pl.lit(invalid)), queries, items, contacts)

    def test_requests_match_by_all_columns(self):
        main = pl.DataFrame({"request_id": ["q"], "user_id": [1], "anchor": [20], "t": [1]})
        with self.assertRaises(ValueError):
            check_requests(main, main.with_columns(t=pl.lit(2, pl.Int64)))
        with self.assertRaises(ValueError):
            check_requests(main, pl.concat([main, main]))

    def test_file_order_and_format(self):
        queries = pl.DataFrame({"request_id": ["b", "a"]})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            path.write_text("request_id,item_ids\nb,-20 30\na,\n")
            self.assertEqual(read_answer(path, queries)["item_ids"].to_list(), ["-20 30", ""])
            with self.assertRaises(ValueError):
                read_answer(path, queries.reverse())
            path.write_text("request_id,item_ids\nb,-20  30\na,\n")
            with self.assertRaises(ValueError):
                read_answer(path, queries)
