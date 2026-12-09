import math
import unittest

import numpy as np

from altamont.detection import outside_ignore_regions
from training import video_eval as ve
from training.distance_experiment import range_at


def bird(x, y, w=10, h=10, name="Other bird"):
    return {"bbox": (x, y, w, h), "name": name, "conf": 0.5}


class IgnoreRegionTest(unittest.TestCase):
    def test_drops_only_detections_centred_inside(self):
        birds = [bird(30, 10), bird(500, 300)]
        kept = outside_ignore_regions(birds, [(20, 8, 390, 50)])
        self.assertEqual([b["bbox"][0] for b in kept], [500])

    def test_no_regions_keeps_everything(self):
        self.assertEqual(len(outside_ignore_regions([bird(30, 10)], [])), 1)


class ScoreTest(unittest.TestCase):
    def setUp(self):
        # video a: one bird found, one false alarm in a bird-free frame. video b: one bird missed.
        self.detections = {
            "a": [([(100, 100, 40, 40)], [bird(100, 100, 40, 40)]), ([], [bird(30, 10, name="Eagle")])],
            "b": [([(200, 200, 40, 40)], [])],
        }

    def test_counts_and_metrics(self):
        table, names = ve.score(self.detections)
        m = ve.metrics(table.sum(axis=0))
        self.assertEqual(names, ["a", "b"])
        self.assertAlmostEqual(m["recall all"], 50.0)
        self.assertEqual(m["false alarms"], 1)
        self.assertAlmostEqual(m["false eagle /1000fr"], 1000 / 3)
        self.assertAlmostEqual(m["bird-free w/ alarm %"], 100.0)

    def test_regions_and_motion_filters(self):
        table, _ = ve.score(self.detections, regions={"a": [(20, 8, 390, 50)]})
        self.assertEqual(ve.metrics(table.sum(axis=0))["false alarms"], 0)
        shares = {"a": [[0.5], [0.0]], "b": [[]]}
        table, _ = ve.score(self.detections, shares, 0.001)
        self.assertEqual(ve.metrics(table.sum(axis=0))["false alarms"], 0)

    def test_bootstrap_interval_contains_point(self):
        rng = np.random.default_rng(1)
        table = np.zeros((30, len(ve.STAT_KEYS)))
        col = ve.STAT_KEYS.index
        table[:, col("total:large (64+ px)")] = 10
        table[:, col("found:large (64+ px)")] = rng.integers(3, 8, 30)
        table[:, col("frames")] = 10
        value, low, high = ve.bootstrap(table)["recall all"]
        self.assertLess(low, value)
        self.assertLess(value, high)
        point, low, high = ve.paired_difference(table, table, "recall all")
        self.assertEqual((point, low, high), (0.0, 0.0, 0.0))


class RangeTest(unittest.TestCase):
    def test_interpolates_on_log_distance(self):
        self.assertAlmostEqual(range_at([100, 200], [0.8, 0.4], 0.6), math.sqrt(100 * 200))
        self.assertTrue(math.isnan(range_at([100, 200], [0.5, 0.4], 0.6)))


if __name__ == "__main__":
    unittest.main()
