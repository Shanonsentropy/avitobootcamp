import math
import unittest

import polars as pl
from polars.testing import assert_frame_equal

from advanced.blend import order
from advanced.graph import cooccurrences, history_for_queries, merge_edges, seeds
from advanced.peers import signatures, visitors, suggest
from advanced.retrieve import FEATURES
from advanced.search import select
from src.settings import HOUR
from valid import target


def log_of(*actions):
    return pl.DataFrame(actions, orient="row", schema=["user_id", "item_id", "ts"]).with_columns(
        cat=pl.lit(7), region=pl.lit(1), loc=pl.lit(1), action=pl.lit(1)
    )


def queries():
    return pl.DataFrame({"qid": [0, 1], "user_id": [1, 1], "anchor": [10, 10], "t": [1, 5]}).with_columns(
        cat=pl.lit(7), region=pl.lit(1)
    )


class ExpandedTest(unittest.TestCase):
    def test_blend_scale_and_ties(self):
        rows = pl.DataFrame({
            "request_id": ["q", "q", "x"], "item_id": [20, 10, 30], "rank": [2, 1, 1],
            "a": [1., 1., 5.], "b": [0., 0., 0.],
        })
        ranked = order(rows, ["a", "b"])
        self.assertEqual(ranked.rows(), [("q", 10, 1), ("q", 20, 2), ("x", 30, 1)])
        different = rows.with_columns(b=pl.Series([5., 1., 3.]))
        scaled = different.with_columns(b=100 * pl.col("b") + 10)
        assert_frame_equal(order(different, ["a", "b"]), order(scaled, ["a", "b"]))
        self.assertEqual(order(different, ["a", "b"])["item_id"][0], 20)

    def test_normalization_keeps_missed_targets(self):
        labels = pl.DataFrame({"request_id": ["q", "q"], "item_id": [10, 20], "gain": [1, 5]})
        rows = pl.DataFrame({"request_id": ["q", "x"], "item_id": [10, 30], "gain": [1, 0]})
        y = target(rows, labels)
        self.assertAlmostEqual(y[0], 1 / (5 + 1 / math.log2(3)))
        self.assertEqual(y[1], 0)

    def test_strict_profile(self):
        old = log_of((1, 20, -1), (1, 30, 0), (1, 40, 1), (1, 50, 1), (2, 60, 2))
        later = log_of((1, 70, 5), (1, 80, 6), (2, 90, 8))
        recent = history_for_queries(queries(), old)
        assert_frame_equal(recent, history_for_queries(queries(), pl.concat([old, later])))
        self.assertEqual(set(recent.filter(pl.col("qid") == 0)["item_id"]), {20, 30})
        self.assertEqual(set(recent.filter(pl.col("qid") == 1)["item_id"]), {20, 30, 40, 50})
        self.assertTrue((recent.join(queries(), on="qid")["last_seen"] < 5).all())
        self.assertEqual(len(seeds(recent, count=2)), 4)

    def test_cooccurrence(self):
        log = log_of(
            (1, 10, -5), (1, 20, -5), (1, 10, -5),
            (2, 20, -10), (2, 10, -5), (3, 10, -1), (3, 20, 0),
        )
        anchors = pl.Series([10])
        part = cooccurrences(log, anchors, 0)
        self.assertEqual(part.select("support", "forward", "back", "together").row(0), (2, 0, 1, 1))
        assert_frame_equal(part, cooccurrences(log.reverse(), anchors, 0))
        chunks = [cooccurrences(x, anchors, 0) for x in log.partition_by("user_id")]
        assert_frame_equal(merge_edges(pl.concat(chunks), 0), merge_edges(part, 0))

    def test_exclude_self_from_peers(self):
        q = queries().head(1)
        log = log_of((1, 10, -5), (1, 21, -2), (2, 10, -4), (2, 22, -1))
        prior = history_for_queries(q, log)
        inputs = signatures(q, prior)
        history = log.sort("user_id", "ts").with_row_index("idx")
        neighbors = visitors(history, inputs, 0)
        pool = suggest(inputs, neighbors, history)
        self.assertIn(22, pool["item_id"])
        self.assertNotIn(21, pool["item_id"])

    def test_order_and_cutoff(self):
        pool = pl.DataFrame({"qid": [0] * 120, "item_id": range(120), "search_score": [1.] * 120})
        assert_frame_equal(select(pool), select(pool.reverse()))
        self.assertEqual(select(pool)["item_id"].to_list(), list(range(100)))
        self.assertFalse(set(FEATURES).intersection({"item_id", "gain", "user_id", "t", "qid", "request_id"}))
        self.assertEqual(len(FEATURES), len(set(FEATURES)))
