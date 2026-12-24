"""Offline checks. No weights, camera, or serial connection needed."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from research import (ASSOCIATION_MODES, ReplayAssociation, score_association, Confirmation, annotations, compare_crops, covered, crop_predictions,
                      paced_replay, paced_video, schedule_frames, projected_hits, score_identities, grid_windows, match_boxes, unmatched_labels, score, single_window,
                      first_projected_entry, forecast_window, ResidualPaths,
                      trajectory_intervals, paired_clip_gain, single_bird_runs, forecast_errors, review_batch,
                      extrapolate_recent, apparent_shift, observation_windows, matched_singleton, observed_forecasts)
from model import find_birds, motion_roi_birds, motion_windows


class SingleWindowTests(unittest.TestCase):
    def test_selective_crop_needs_distinct_competitive_motion(self):
        mask = np.zeros((720, 1280), np.uint8)
        mask[200:220, 200:220] = 255
        mask[200:220, 260:280] = 255
        mask[400:405, 900:905] = 255
        first = single_window(mask)
        self.assertEqual(single_window(mask, second=True), first)
        mask[400:419, 900:919] = 255
        pair = single_window(mask, second=True)
        self.assertEqual(pair[:1], first)
        self.assertEqual(len(pair), 2)
        self.assertTrue(pair[1][0] <= 900 < pair[1][2])

    def test_size_counts_follow_unique_enclosed_labels(self):
        boxes = [(0, 0, 15, 8), (20, 0, 36, 10), (40, 0, 72, 8), (90, 0, 110, 9)]
        sizes = {}
        bird = dict(bbox=(20, 0, 16, 10), conf=.7)
        match_boxes([bird], boxes, [(0, 0, 100, 100)] * 2, sizes)
        self.assertEqual(sizes, {"under16": {"labels": 1, "misses": 1},
                                 "16to31": {"labels": 1, "misses": 0},
                                 "32plus": {"labels": 1, "misses": 1}})

    def test_enclosed_hits_can_hide_misses_and_replaced_matches(self):
        boxes = [(x, 0, x+10, 10) for x in (0, 20, 40, 60)]
        birds = [dict(bbox=(x, 0, 10, 10), conf=.8) for x in (0, 20, 40)]
        baseline = unmatched_labels([birds[0], birds[2]], boxes)
        rows = {}
        match_boxes(birds[:2], boxes, [(0, 0, 45, 20)], baseline=baseline, breakdown=rows)
        self.assertEqual(rows["under16"]["enclosed"],
                         dict(labels=2, full_hits=1, merged_hits=2, gained=1, lost=0))
        self.assertEqual(rows["under16"]["outside"],
                         dict(labels=2, full_hits=1, merged_hits=0, gained=0, lost=1))

    def test_compact_motion_beats_a_longer_edge(self):
        mask = np.zeros((720, 1280), np.uint8)
        mask[200:205, 200:320] = 255
        mask[400:412, 900:912] = 255
        left, top, right, bottom = single_window(mask)[0]
        self.assertTrue(left <= 900 < right and top <= 400 < bottom)
        self.assertEqual((right-left, bottom-top), (320, 320))
        self.assertLess(320, left)

    def test_skip_noise_and_camera_sweeps(self):
        mask = np.zeros((720, 1280), np.uint8)
        mask[10:12, 20:22] = 255
        self.assertEqual(single_window(mask), [])
        mask.fill(255)
        self.assertEqual(single_window(mask), [])

    def test_one_crop_at_the_border(self):
        mask = np.zeros((720, 1280), np.uint8)
        mask[-15:, -15:] = 255
        mask[:5, :5] = 255
        self.assertEqual(single_window(mask), [(960, 400, 1280, 720)])


class IdentityTests(unittest.TestCase):
    @staticmethod
    def bird(track, x=0, **extra):
        return dict(track_id=track, bbox=(x, 0, 10, 10), conf=.9, **extra)

    def test_gap_recovery_switch_and_terminal_loss(self):
        labels = {i: [(1, 0, 0, 10, 10)] for i in range(7)}
        out = {0: [self.bird(6)], 2: [self.bird(6)], 5: [self.bird(7)]}
        result = score_identities(labels, out)
        self.assertEqual((result["gaps"], result["fragments"], result["same_id_recoveries"]), (3, 2, 1))
        self.assertEqual((result["transitions"], result["switches"]), (2, 1))

    def test_reordered_labels_and_duplicate_forecast(self):
        a, b = (10, 0, 0, 10, 10), (20, 30, 0, 40, 10)
        labels = {i: [a, b] if i % 2 == 0 else [b, a] for i in range(14)}
        self.assertEqual(score_identities(labels, {}, history_frames=10)["eligible"], 0)
        duplicate = dict(self.bird(4, forecast=(5, 5)), conf=.5)
        out = {8: [duplicate, self.bird(2, 30, forecast=(38, 9)), self.bird(1)],
               9: [self.bird(1, 30), self.bird(2)]}
        result = score_identities(labels, out)
        self.assertEqual((result["eligible"], result["supported"], result["errors"]), (2, 1, [5.]))
        self.assertEqual((result["matched"], result["switches"], result["unmatched_forecast_boxes"]), (4, 2, 1))

    def test_missing_annotation_breaks_continuity(self):
        labels = {i: [(1, 0, 0, 10, 10)] for i in range(14)}
        labels[7] = []
        out = {6: [self.bird(1)], 7: [self.bird(1, forecast=(5, 5))], 8: [self.bird(3)]}
        result = score_identities(labels, out)
        self.assertEqual((result["transitions"], result["eligible"], result["unmatched_forecast_boxes"]), (0, 0, 1))
        labels[7] = labels[6] * 2
        with self.assertRaises(ValueError):
            score_identities(labels, out)


class AssociationTests(unittest.TestCase):
    @staticmethod
    def bird(x, size=12):
        return dict(bbox=(x, 10, size, size), conf=.8)

    def test_weak_boxes_need_two_observations_and_recent_strong_support(self):
        tracker = ReplayAssociation("hybrid", weak_floor=.05)
        weak = dict(self.bird(30), conf=.1)
        self.assertEqual(tracker.update([weak], 0, 25), [])
        tracker.update([self.bird(30)], 1, 25)
        self.assertEqual(tracker.update([weak], 2, 25), [])
        tracker.update([self.bird(30)], 3, 25)
        for i in (4, 5):
            boxes = tracker.update([weak, dict(weak, bbox=(400, 0, 12, 12))], i, 25)
            self.assertEqual([b["track_id"] for b in boxes], [1])
        self.assertEqual(tracker.update([weak], 6, 25), [])
        self.assertEqual(tracker.next_id, 2)

    def test_strong_assignment_precedes_weak_and_respects_floor(self):
        tracker = ReplayAssociation("hybrid", weak_floor=.05)
        for i in range(4):
            tracker.update([self.bird(30), self.bird(110)], i, 25)
        boxes = [dict(self.bird(30), conf=.11), self.bird(40), dict(self.bird(110), conf=.05)]
        out = tracker.update(boxes, 4, 25)
        self.assertEqual([(b["track_id"], b["conf"]) for b in out], [(1, .8)])
        self.assertIn("forecast", out[0])
        self.assertEqual(len(boxes), 3)
        out = tracker.update([dict(self.bird(110), conf=.25)], 5, 25)
        self.assertEqual(out[0]["track_id"], 2)
        self.assertIn("forecast", out[0])
        for i in range(6, 20):
            tracker.update([], i, 25)
        self.assertEqual(tracker.last_strong, {})

    def test_unique_fast_start_only_uses_adjacent_compatible_singletons(self):
        for previous, current, step, expected in [
            ([0], [90], 1, [1]), ([0], [101], 1, [2]), ([0], [90], 2, [2]),
            ([0], [80, 90], 1, [2, 3]), ([0, 10], [90], 1, [3]),
            ([0], [90, 4], 1, [2, 1])
        ]:
            tracker = ReplayAssociation("hybrid", start_radius=100)
            tracker.update([self.bird(x) for x in previous], 0, 25)
            out = tracker.update([self.bird(x) for x in current], step, 25)
            self.assertEqual([b["track_id"] for b in out], expected)
        tracker = ReplayAssociation("hybrid", start_radius=100)
        tracker.update([self.bird(0)], 0, 25)
        self.assertEqual(tracker.update([self.bird(60, 36)], 1, 25)[0]["track_id"], 2)

    def test_invalid_secondary_match_configuration(self):
        for mode, opts in [("base", dict(weak_floor=.1)), ("overlap", dict(start_radius=100)),
                           ("hybrid", dict(weak_floor=.25)), ("hybrid", dict(weak_floor=0)),
                           ("hybrid", dict(start_radius=float("nan")))]:
            with self.assertRaises(ValueError):
                ReplayAssociation(mode, **opts)

    def test_slow_inference_spreads_five_observations(self):
        with self.assertRaises(ValueError):
            ReplayAssociation(max_span_frames=3)
        for span in (8, 9):
            tracker = ReplayAssociation("hybrid", max_span_frames=span)
            for i in (0, 2, 4, 6, 9):
                bird = tracker.update([self.bird(i)], i, 25)[0]
            self.assertEqual("forecast" in bird, span == 9)
            if span == 9:
                np.testing.assert_allclose(bird["forecast"], (20, 16))

    def test_gap_and_expiration(self):
        for mode in ASSOCIATION_MODES:
            tracker = ReplayAssociation(mode)
            identity = tracker.update([self.bird(20)], 0, 25)[0]["track_id"]
            tracker.update([], 1, 25)
            self.assertEqual(tracker.update([self.bird(24)], 2, 25)[0]["track_id"], identity)
            self.assertNotEqual(tracker.update([self.bird(24)], 16, 25)[0]["track_id"], identity)

    def test_overlap_recovers_large_close_bird_after_pose_change(self):
        for mode, expected in (("hybrid", 2), ("overlap", 1)):
            tracker = ReplayAssociation(mode)
            tracker.update([self.bird(0, 300)], 0, 25)
            self.assertEqual(tracker.update([self.bird(90, 300)], 1, 25)[0]["track_id"], expected)

    def test_overlap_rejects_ambiguous_edges_and_old_observations(self):
        for old, new, frame in [
            ([0, 180], [90], 1), ([90], [0, 180], 1), ([0], [90], 3), ([0], [120], 1)
        ]:
            tracker = ReplayAssociation("overlap")
            tracker.update([self.bird(x, 300) for x in old], 0, 25)
            ids = [b["track_id"] for b in tracker.update([self.bird(x, 300) for x in new], frame, 25)]
            self.assertTrue(all(k > len(old) for k in ids))
            self.assertEqual(len(set(ids)), len(ids))

    def test_recovered_track_beats_a_stale_single_detection(self):
        tracker = ReplayAssociation("overlap")
        tracker.update([self.bird(0, 300), self.bird(90, 300)], 0, 25)
        for i in (1, 2):
            tracker.update([self.bird(0, 300)], i, 25)
        self.assertEqual(tracker.update([self.bird(90, 300)], 3, 25)[0]["track_id"], 1)

    def test_large_overlap_still_respects_existing_matches(self):
        tracker = ReplayAssociation("overlap")
        tracker.update([self.bird(0, 300)], 0, 25)
        birds = tracker.update([self.bird(90, 300), self.bird(2, 300)], 1, 25)
        self.assertEqual([b["track_id"] for b in birds], [2, 1])

    def test_motion_guard_keeps_identity_but_skips_jitter(self):
        for step, expected in [(0, False), (1, False), (2, True)]:
            tracker = ReplayAssociation("guarded")
            for i in range(5):
                bird = tracker.update([self.bird(step*i + i%2)], i, 25)[0]
                self.assertEqual(bird["track_id"], 1)
            self.assertEqual("forecast" in bird, expected)

    def test_dwell_filter_needs_sustained_stationary_track(self):
        tracker = ReplayAssociation("dwell")
        for i in range(11):
            bird = tracker.update([self.bird(20)], i, 25)[0]
            self.assertEqual("forecast" in bird, 4 <= i < 10)
        bird = tracker.update([self.bird(23)], 11, 25)[0]
        self.assertEqual(bird["track_id"], 1)
        self.assertIn("forecast", bird)
        for i in range(12, 18):
            tracker.update([], i, 25)
        self.assertTrue("forecast" not in tracker.update([self.bird(23)], 18, 25)[0])

    def test_cluster_ignores_one_outlier_but_releases_a_departing_track(self):
        tracker = ReplayAssociation("cluster")
        for i in range(11):
            bird = tracker.update([self.bird(24 if i == 5 else 20)], i, 25)[0]
        self.assertNotIn("forecast", bird)
        for i in range(11, 15):
            bird = tracker.update([self.bird(20+2*(i-10))], i, 25)[0]
        self.assertIn("forecast", bird)
        self.assertEqual(bird["track_id"], 1)

    def test_competing_tracks_follow_direction_when_order_flips(self):
        tracker = ReplayAssociation("hybrid")
        for i in range(5):
            detections = [self.bird(5*i), self.bird(32-5*i)]
            out = tracker.update(sorted(detections, key=lambda b: b["bbox"]), i, 25)
        self.assertEqual([b["track_id"] for b in out], [2, 1])

    def test_assignment_cannot_reuse_id(self):
        tracker = ReplayAssociation("adaptive")
        tracker.update([self.bird(20)], 0, 25)
        out = tracker.update([self.bird(23), self.bird(24)], 1, 25)
        self.assertEqual(len({b["track_id"] for b in out}), 2)

    def test_forecast_with_actual_association_and_changed_id(self):
        tracker = ReplayAssociation()
        labels = {i: [(2*i, 10, 2*i+12, 22)] for i in range(14)}
        out = {}
        for i in range(14):
            out[i] = tracker.update([self.bird(2*i)] if i not in (1, 3, 5, 7) else [], i, 25)
        result = score_association(labels, out)
        self.assertEqual((result["eligible"], result["supported"]), (1, 1))
        self.assertAlmostEqual(result["errors"][0], 0)
        self.assertEqual(result["by_speed"]["1to5"], dict(eligible=1, supported=1))
        self.assertEqual(result["singleton_id_changes"], 0)
        out[8][0]["track_id"] = 100
        self.assertEqual(score_association(labels, out)["singleton_id_changes"], 2)


class IntervalTests(unittest.TestCase):
    def test_clip_maximum_and_origin_weighting(self):
        run = [(i, 0) for i in range(8)]
        cal = {i: [run] for i in range(9)}
        result = trajectory_intervals(cal, {"a": [run], "b": [[(2*i, 0) for i in range(8)]]}, (2, 4))
        self.assertEqual(result[2]["origins"], 4)
        stationary = result[2]["methods"]["stationary"]
        self.assertEqual(stationary, dict(ade=2.25, fde=3., radius=2., clips_covered=1))
        self.assertEqual(result[2]["methods"]["linear"]["fde"], 0.)
        self.assertEqual(result[4]["origins"], 0)

    def test_disjoint_clips_and_insufficient_calibration(self):
        clip = {"a": [[(0, 0)]*6]}
        with self.assertRaises(ValueError):
            trajectory_intervals(clip, clip)
        values = trajectory_intervals(clip, {"b": clip["a"]}, (1,))
        self.assertIsNone(values[1]["methods"]["linear"]["radius"])


class ForecastTests(unittest.TestCase):
    def test_gap_aware_fit_uses_actual_frame_times(self):
        labels = {i: [(2*i, 0, 2*i+10, 10)] for i in range(14)}
        seen = {i: (2*i+5, 5) for i in (0, 2, 4, 6, 8)}
        error = list(observed_forecasts(labels, seen, 25))
        self.assertEqual(len(error), 1)
        static, linear, decay = error[0]
        self.assertAlmostEqual(static, 10)
        self.assertAlmostEqual(linear, 0)
        self.assertGreater(decay, 0)
        self.assertLess(decay, static)

    def test_observation_support_does_not_fill_missing_detections(self):
        labels = {i: [(0, 0, 10, 10)] for i in range(14)}
        seen = {i: (5, 5) for i in (0, 2, 4, 6, 8)}
        self.assertEqual(observation_windows(labels, seen), (1, 1, 0, 1))
        seen.pop(8)
        self.assertEqual(observation_windows(labels, seen), (1, 0, 0, 0))
        labels[5] = []
        self.assertEqual(observation_windows(labels, seen), (0, 0, 0, 0))
        bird = dict(bbox=(0, 0, 10, 10), conf=.9)
        self.assertEqual(matched_singleton([bird], labels[0]), (5, 5))
        self.assertIsNone(matched_singleton([bird], labels[0]*2))

    def test_decay_limits_forecast_after_a_gap(self):
        points = [(3*i, 4*i) for i in range(5)]
        stationary, linear, decay = extrapolate_recent(points, 9, 25)
        np.testing.assert_allclose(stationary, [12, 16])
        np.testing.assert_allclose(linear, [39, 52])
        self.assertGreater(np.linalg.norm(decay-stationary), 0)
        self.assertLess(np.linalg.norm(decay-stationary), np.linalg.norm(linear-stationary))

    def test_shift_rejects_textureless_and_recovers_translation(self):
        from cv2 import warpAffine, BORDER_WRAP
        blank = np.zeros((360, 640, 3), np.uint8)
        self.assertIsNone(apparent_shift(blank, blank))
        rng = np.random.default_rng(23)
        image = rng.integers(0, 255, blank.shape, dtype=np.uint8)
        shifted = warpAffine(image, np.float32([[1, 0, 8], [0, 1, 6]]),
                             (640, 360), borderMode=BORDER_WRAP)
        self.assertAlmostEqual(apparent_shift(image, shifted), 10, delta=1.5)

    def test_only_consecutive_single_labels(self):
        box = [(0, 0, 10, 10)]
        labels = {0: box, 1: box, 3: box, 4: [], 5: box, 6: box*2, 7: box}
        self.assertEqual([[i for i, _ in run] for run in single_bird_runs(labels)],
                         [[0, 1], [3], [5], [7]])

    def test_linear_baseline_predicts_constant_velocity(self):
        run = [(i, (10+i*3, 20+i*2)) for i in range(12)]
        errors = list(forecast_errors(run, 25, (5,)))
        self.assertEqual(len(errors), 3)
        for _, (static, linear, kalman, wide) in errors:
            self.assertAlmostEqual(static, 5*np.sqrt(13))
            self.assertAlmostEqual(linear, 0)
            self.assertTrue(np.isfinite(kalman))
            self.assertLess(wide, kalman)

    def test_bootstrap_respects_empty_and_positive_clips(self):
        rows = [{"new": [5, 1, 5], "old": [3, 0, 7]},
                {"new": [0, 4, 0], "old": [0, 1, 0]}]
        gain = paired_clip_gain(rows, "new", "old")
        self.assertEqual(gain["recall_gain_pp"], 20)
        self.assertEqual(gain["recall_gain_95pct_pp"], [20, 20])
        self.assertEqual(gain["extra_unmatched"], 4)
        self.assertEqual(gain["improved_clips"], 1)


class ConfirmationTests(unittest.TestCase):
    @staticmethod
    def bird(x, y=10, size=12):
        return dict(bbox=(x, y, size, size), conf=.15)

    def test_nearby_bird_builds_evidence_and_gap_resets(self):
        state = Confirmation()
        self.assertEqual(state.update([self.bird(20)]), [1])
        self.assertEqual(state.update([self.bird(25)]), [2])
        self.assertEqual(state.update([self.bird(30)]), [3])
        self.assertEqual(state.update([]), [])
        self.assertEqual(state.update([self.bird(30)]), [1])

    def test_one_previous_box_cannot_confirm_two_birds(self):
        state = Confirmation()
        state.update([self.bird(20)])
        counts = state.update([self.bird(21), self.bird(23)])
        self.assertEqual(sorted(counts), [1, 2])
        self.assertEqual(state.update([self.bird(200), self.bird(21, size=60)]), [1, 1])

    def test_reordered_birds_keep_separate_counts(self):
        state = Confirmation()
        state.update([self.bird(20)])
        state.update([self.bird(21), self.bird(200)])
        self.assertEqual(state.update([self.bird(201), self.bird(22)]), [2, 3])


class ReplayTests(unittest.TestCase):
    def test_lower_score_request_is_local_to_the_pilot(self):
        import config
        from research import paced_tracker
        pilot = Mock(names={0: "bird"})
        pilot.predict.return_value = [Mock(boxes=[])]
        frame = np.zeros((320, 320, 3), np.uint8)
        low = paced_tracker("weak").weak_floor
        self.assertEqual(paced_tracker("fast-start").start_radius, 100)
        find_birds(pilot, False, frame, pilot_size=512, pilot_confidence=low)
        find_birds(pilot, False, frame)
        self.assertEqual([c.kwargs["conf"] for c in pilot.predict.call_args_list],
                         [.05, config.DETECTOR_CONFIDENCE])
        with self.assertRaises(ValueError):
            find_birds(pilot, False, frame, pilot_confidence=low)
        with self.assertRaises(ValueError):
            paced_tracker("unknown")

    def test_pilot_size_is_local_to_one_call(self):
        tile = np.zeros((320, 320, 3), np.uint8)
        pilot = Mock(names={0: "bird"})
        pilot.predict.return_value = [Mock(boxes=[])]
        find_birds(pilot, False, tile, pilot_size=832)
        find_birds(pilot, False, tile)
        self.assertEqual([c.kwargs["imgsz"] for c in pilot.predict.call_args_list], [832, 320])

    def test_no_sweep_on_stock_weights(self):
        stock = Mock(names={14: "bird"})
        with self.assertRaises(ValueError):
            find_birds(stock, True, np.zeros((320, 320, 3)), pilot_size=832)
        stock.predict.assert_not_called()

    def test_duplicate_and_borderline_matches(self):
        boxes = [(10, 20, 30, 40)]
        half = dict(bbox=(10, 20, 10, 20), conf=.8)
        self.assertEqual(match_boxes([half, half], boxes), (1, 1, 0))
        self.assertEqual(match_boxes([half], []), (0, 1, 0))
        self.assertEqual(match_boxes([], boxes), (0, 0, 1))

    def test_coverage_does_not_reassign_a_partial_match(self):
        boxes = [(0, 0, 10, 10), (2, 0, 12, 10), (40, 0, 50, 10)]
        bird = dict(bbox=(2, 0, 10, 10), conf=.9)
        windows = [(0, 0, 10, 10)] * 2
        self.assertEqual(match_boxes([bird], boxes, windows), (1, 0, 2, 1, 1))
        self.assertEqual(match_boxes([bird], boxes, []), (1, 0, 2, 0, 0))

    def test_crop_box_maps_back_before_suppression(self):
        image = np.zeros((80, 160, 3), np.uint8)
        full = [dict(bbox=(100, 45, 12, 12), conf=.6)]
        def detect(crop):
            self.assertEqual(crop.shape, (40, 60, 3))
            return [dict(bbox=(10, 5, 12, 12), conf=.9)]
        merged = crop_predictions(image, full, [(90, 40, 150, 80)], detect)
        self.assertEqual(merged, [dict(bbox=(100, 45, 12, 12), conf=.9)])
        self.assertEqual(full[0]["conf"], .6)

    def test_numeric_sampling_resets_per_clip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ["a_10", "a_2", "a_9", "b_3"]:
                (folder / (name + ".png")).touch()
            with patch("research.read_sample", return_value=(None, [])):
                selected = [(c, i) for c, i, _, _ in annotations(folder, 2)]
            self.assertEqual(selected, [("a", 2), ("a", 10), ("b", 3)])


class GridTests(unittest.TestCase):
    def test_rotating_grid_preserves_cost_and_visits_all_positions(self):
        windows = [(0, 0, 320, 320), (45, 49, 565, 460), (60, 80, 400, 400)]
        locations = set()
        for phase in range(12):
            grid = list(grid_windows(windows, (720, 1280), phase))
            locations.add(grid[0][:2])
            self.assertEqual(len(grid), len(windows))
            for (x, y, u, v), (a, b, c, d) in zip(grid, windows):
                self.assertEqual((u-x, v-y), (c-a, d-b))
                self.assertTrue(0 <= x < u <= 1280 and 0 <= y < v <= 720)
        self.assertEqual(len(locations), 12)

    def test_partial_boxes_and_duplicate_views(self):
        boxes = [(0, 0, 20, 10), (60, 60, 110, 90)]
        self.assertEqual(covered(boxes, [(0, 0, 100, 100)] * 2), 1)

    def test_empty_motion_and_missing_labels(self):
        import cv2
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mask = np.zeros((720, 1280), np.uint8)
            cv2.imwrite(str(folder/'quiet_0.png'), mask)
            with self.assertRaises(FileNotFoundError):
                compare_crops(folder)
            (folder/'quiet_0.txt').write_text("20 20 30 30")
            mask[20:30, 20:30] = 255
            cv2.imwrite(str(folder/'moving_1.png'), mask)
            (folder/'moving_1.txt').write_text("20 20 30 30")
            result = compare_crops(folder)
            self.assertEqual((result['boxes'], result['motion'], result['crops_per_method']), (2, 1, 1))
            self.assertAlmostEqual(result['grid_mean'], 1/12)
            self.assertEqual(result['ties'], 1)
            self.assertTrue(0 <= result['gain_95pct_pp'][0] <= result['gain_pp'])


class TelemetryFileTests(unittest.TestCase):
    def test_existing_log_stops_before_opening_the_video(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import main

        with TemporaryDirectory() as tmp, patch("main.available_trackers", return_value=["MIL"]), \
                patch("main.open_video") as capture:
            log = Path(tmp) / "flight.csv"
            log.write_bytes(b"keep me")
            with self.assertRaisesRegex(SystemExit, "Log already exists"):
                main.process_video(Mock(tracker="MIL", log=log))
            capture.assert_not_called()
            self.assertEqual(log.read_bytes(), b"keep me")

    def test_two_runs_cannot_claim_the_same_log(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import main

        with TemporaryDirectory() as tmp, patch("main.available_trackers", return_value=["MIL"]), \
                patch("main.open_video") as capture, patch("main.FrameClock"), \
                patch("main.load_model") as load, patch("main.Monitor") as monitor:
            log = Path(tmp) / "flight.csv"
            args = Mock(tracker="MIL", log=log, source="flight.mp4", turbine=None,
                        pick_turbine=False, model="detector.pt", serial=None)

            def first_run(_):
                log.write_text("first recording")
                return Mock(), False

            load.side_effect = first_run
            with self.assertRaisesRegex(SystemExit, "Log already exists"):
                main.process_video(args)
            capture.return_value.release.assert_called_once()
            monitor.assert_not_called()
            self.assertEqual(log.read_text(), "first recording")

    def test_fresh_log_closes_on_end_of_file(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import main

        with TemporaryDirectory() as tmp, patch("main.available_trackers", return_value=["MIL"]), \
                patch("main.open_video") as capture, patch("main.FrameClock"), \
                patch("main.load_model", return_value=(Mock(), False)), patch("main.Monitor"), \
                patch("builtins.print"):
            log = Path(tmp) / "new" / "flight.csv"
            args = Mock(tracker="MIL", log=log, source="flight.mp4", turbine=None,
                        pick_turbine=False, headless=True, serial=None, stabilize=False)
            capture.return_value.read.return_value = False, None
            main.process_video(args)
            self.assertEqual(log.read_text().strip().split(","), main.CSV_COLUMNS)
            capture.return_value.release.assert_called_once()


class DisplayGeometryTests(unittest.TestCase):
    def test_fitted_image_bounds_and_native_fast_path(self):
        from backend import resize_frame
        from model import analysis_rect

        for height, width, rect in [(480, 640, (160, 0, 960, 720)),
                                    (600, 1600, (0, 120, 1280, 480)),
                                    (720, 1280, (0, 0, 1280, 720))]:
            image = np.full((height, width, 3), 123, np.uint8)
            self.assertEqual(analysis_rect(image.shape), rect)
            scaled = resize_frame(image)
            self.assertEqual(scaled.shape, (720, 1280, 3))
            x, y, w, h = rect
            self.assertTrue(np.all(scaled[y:y+h, x:x+w] == 123))
            self.assertEqual(np.count_nonzero(scaled), w*h*3)
            if (height, width) == (720, 1280):
                self.assertIs(image, scaled)

    def test_tiles_and_motion_use_the_same_fitted_coordinates(self):
        from model import tiled_birds

        src = np.zeros((480, 640, 3), np.uint8)
        mask = np.zeros((720, 1280), np.uint8)
        mask[0:8, 8:16] = 255  # Outside the picture, ignore this component.
        mask[690:700, 1090:1100] = 255
        target = dict(bbox=(1090, 690, 15, 15), conf=.9)
        with patch("model.find_birds", side_effect=[[], [dict(target, bbox=(300, 300, 10, 10))]]) as find:
            self.assertEqual(motion_roi_birds(None, False, src, mask, mask), [target])
            self.assertEqual(find.call_count, 2)
        with patch("model.find_birds", return_value=[dict(target, bbox=(620, 460, 10, 10))]):
            self.assertEqual(tiled_birds(None, False, src), [target])

    def test_small_markers_stay_centered_and_circles_stay_circular(self):
        from frontend import Dashboard

        for scale in (1, 2):
            view = Dashboard(scale=scale)
            x, y, w, h = view._bracket_box((118, 93, 8, 10))
            self.assertEqual((w, h), (36, 36))
            np.testing.assert_allclose([x+w/2, y+h/2], view._to_view(122, 98))
            cx, cy = view._to_view(640, 360)
            self.assertAlmostEqual(view._to_view(890, 360)[0]-cx, view._to_view(640, 610)[1]-cy)


class CropTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((720, 1280), np.uint8)

    def test_nearby_motion_leaves_room_for_a_distant_bird(self):
        for x, size in [(310, 20), (355, 16), (392, 12), (1100, 5)]:
            self.mask[300:300+size, x:x+size] = 255
        windows = motion_windows(self.mask, self.mask.shape)
        self.assertEqual(len(windows), 2)
        for x in (310, 355, 392, 1100):
            self.assertTrue(any(l <= x and r >= x+5 and t <= 300 < b
                                for l, t, r, b in windows))

    def test_keep_a_second_crop_near_the_first_edge(self):
        self.mask[310:330, 310:330] = 255
        self.mask[315:325, 468:478] = 255
        self.assertEqual(len(motion_windows(self.mask, self.mask.shape)), 2)

    def test_still_frame_noise_and_full_frame_do_not_repeat_inference(self):
        self.mask[20:22, 20:22] = 255
        self.assertFalse(motion_windows(self.mask, self.mask.shape))
        self.mask.fill(255)
        with patch("model.find_birds", return_value=[]) as detect:
            motion_roi_birds(None, False, self.mask, self.mask, self.mask)
            self.assertEqual(detect.call_count, 1)

    def test_three_crop_limit(self):
        for y, x in [(0, 0), (0, 1270), (710, 0), (710, 1270)]:
            self.mask[y:y+10, x:x+10] = 255
        self.assertEqual(len(motion_windows(self.mask, self.mask.shape)), 3)

    def test_native_corner_maps_back_and_merges_with_full_frame(self):
        self.mask[-10:, -10:] = 255
        source = np.zeros((1440, 2560, 3), np.uint8)
        full = dict(bbox=(1270, 710, 8, 8), conf=.5)
        crop = dict(bbox=(300, 300, 16, 16), conf=.9)
        with patch("model.find_birds", side_effect=[[full], [crop]]):
            birds = motion_roi_birds(None, False, source, self.mask, self.mask)
        self.assertEqual(birds, [dict(full, conf=.9)])


class PacedReplayTests(unittest.TestCase):
    def test_display_uses_delivery_time_and_expires_old_boxes(self):
        from frontend import delivered_results
        sample = dict(frame=0, lag_ms=40, tracks=[{"id": 1}])
        empty = dict(frame=2, lag_ms=41, tracks=[])
        late = dict(frame=6, lag_ms=200, tracks=[{"id": 2}])
        replay = dict(timeline=[sample, empty, late], frames=12, fps=25, forecast_frames=5)
        rows = list(delivered_results(replay))
        self.assertEqual(rows, [None]+[sample]*3+[empty]*3+[None]*5)

    def test_display_uses_newest_completed_frame_only(self):
        from frontend import delivered_results
        a, b = dict(frame=0, lag_ms=42), dict(frame=1, lag_ms=35)
        replay = dict(timeline=[a, b], frames=4, fps=25, forecast_frames=5)
        self.assertEqual(list(delivered_results(replay)), [None, None, b, b])

    def test_replay_panel_keeps_one_point_per_observation(self):
        from frontend import replay_panel
        track = dict(id=3, xywh=[0, 5, 45, 32], confidence=.86, forecast_xy=[-14, 30])
        row = dict(frame=0, lag_ms=40, tracks=[track])
        replay = dict(fps=25, frames=7, forecast_frames=5, size=640, policy="latest")
        image = np.zeros((96, 80, 3), np.uint8)
        history = {}
        for i, visible in enumerate([None, row, row]):
            panel = replay_panel(image, replay, i, visible, history)
            self.assertEqual(panel.shape, (900, 1600, 3))
        self.assertEqual(len(history[3]), 1)
        self.assertFalse(image.any())

    def test_render_will_not_replace_existing_video(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from frontend import render_paced
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"source.mp4"
            path.write_bytes(b"unchanged")
            with self.assertRaises(ValueError):
                render_paced(path, {}, path)
            self.assertEqual(path.read_bytes(), b"unchanged")

    def run_clock(self, policy, costs, grab_ms=0, retrieve_ms=0):
        now = 0.
        events = []
        cap = Mock()

        def advance(seconds):
            nonlocal now
            now += seconds

        def grab():
            events.append(now)
            advance(grab_ms/1000)
            return True

        def retrieve():
            advance(retrieve_ms/1000)
            return True, len(events)-1

        def process(image, index):
            self.assertEqual(index, image)
            advance(costs[index]/1000)
            return image

        cap.grab.side_effect = grab
        cap.retrieve.side_effect = retrieve
        outputs, lag = paced_replay(cap, len(costs), 25, policy, process, clock=lambda: now, wait=advance)
        self.assertEqual(len(costs), cap.grab.call_count)
        self.assertEqual(len(outputs), cap.retrieve.call_count)
        self.assertTrue(all(t >= i/25 for i, t in enumerate(events)))
        return list(outputs), list(lag.values())

    def test_latest_includes_skip_decode_and_drains_last_arrival(self):
        frames, times = self.run_clock("latest", [105, 20, 20, 20, 20], 6, 3)
        self.assertEqual(frames, [0, 3, 4])
        np.testing.assert_allclose(times, [114, 35, 29])

    def test_decisions_never_use_future_costs(self):
        for policy in ("fifo", "alternate", "latest"):
            a, _ = self.run_clock(policy, [45, 56, 23, 20, 18])
            b, _ = self.run_clock(policy, [45, 56, 23, 240, 900])
            self.assertEqual([i for i in a if i <= 3], [i for i in b if i <= 3])

    def test_fifo_and_alternate_keep_fixed_indices(self):
        frames, times = self.run_clock("fifo", [100, 20, 20], 2, 1)
        self.assertEqual(frames, [0, 1, 2])
        np.testing.assert_allclose(times, [103, 86, 69])
        frames, times = self.run_clock("alternate", [100, 10, 20], 2, 1)
        self.assertEqual(frames, [0, 2])
        np.testing.assert_allclose(times, [103, 48])

    def test_local_video_exports_actual_offsets_and_expired_forecasts(self):
        import json
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import cv2

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"bird.avi"
            weights = Path(tmp)/"bird.pt"
            weights.write_bytes(b"test")
            path.touch()
            cap = Mock()
            image = np.zeros((100, 200, 3), np.uint8)
            cap.get.side_effect = lambda key: 25 if key == cv2.CAP_PROP_FPS else 6
            cap.read.return_value = True, image
            detector = Mock(names={0: "bird"})
            bird = dict(bbox=(np.int64(20), 30, 10, 10), conf=.9)
            def play(source, count, fps, policy, process):
                self.assertEqual((count, fps, policy), (6, 25, "latest"))
                return {i: process(image, i) for i in range(6)}, {i: 50*i for i in range(6)}
            with patch.dict(sys.modules, torch=Mock()), patch("cv2.VideoCapture", return_value=cap), \
                    patch("model.load_model", return_value=(detector, False)), \
                    patch("model.find_birds", return_value=[bird]), patch("research.paced_replay", play):
                result = paced_video(path, weights)
            timeline = json.loads(json.dumps(result))["timeline"]
            self.assertEqual(result["processed"], 6)
            self.assertNotIn("forecast_xy", timeline[3]["tracks"][0])
            self.assertEqual(timeline[5]["tracks"][0]["remaining_ms"], -50.)
            np.testing.assert_allclose(timeline[5]["tracks"][0]["forecast_xy"], (25., 35.))
            self.assertEqual(cap.release.call_count, 2)

    def test_paced_mode_rejects_nonlocal_sources_before_loading(self):
        from pathlib import Path
        with patch("model.load_model") as load:
            with self.assertRaises(ValueError):
                paced_video(Path("webcam"), Path("unused.pt"))
            load.assert_not_called()

    def test_incomplete_video_and_invalid_inputs(self):
        cap = Mock()
        cap.grab.return_value = False
        for n, fps, policy in ((0, 25, "fifo"), (1, 0, "fifo"), (1, 25, "bad"), (1, 25, "latest")):
            with self.assertRaises(ValueError):
                paced_replay(cap, n, fps, policy, Mock())
        cap.grab.return_value = True
        cap.retrieve.return_value = False, None
        with self.assertRaises(ValueError):
            paced_replay(cap, 1, 25, "fifo", Mock())

    def test_origins_keep_unprocessed_frames_and_stationary_baseline(self):
        labels = {i: [("A", 4*i, 0, 4*i+10, 10)] for i in range(15)}
        bird = dict(track_id=1, bbox=(32, 0, 10, 10), conf=.9, forecast=(57, 5))
        rows = []
        result = score_identities(labels, {8: [bird]}, origins=rows)
        self.assertEqual((result["eligible"], result["supported"]), (2, 1))
        self.assertEqual(rows[0], dict(frame=8, identity="A", side=10, displacement=20,
                                       error=0., stationary_error=20.))
        self.assertIsNone(rows[1]["error"])
        self.assertIsNone(rows[1]["stationary_error"])


class SchedulingTests(unittest.TestCase):
    def test_backlog_and_replacement_at_completion(self):
        costs = {5: 120, 6: 60, 7: 80, 8: 60, 9: 40}
        self.assertEqual(schedule_frames(costs, 25), {5: 120, 6: 140, 7: 180, 8: 200, 9: 200})
        self.assertEqual(schedule_frames(costs, 25, "latest"), {5: 120, 8: 60, 9: 60})
        self.assertEqual(schedule_frames(costs, 25, "drop"), {5: 120, 8: 60})
        self.assertEqual(schedule_frames(costs, 25, "alternate"), {5: 120, 7: 120, 9: 80})

    def test_gaps_empty_and_invalid_costs(self):
        self.assertEqual(schedule_frames({}, 25), {})
        self.assertEqual(schedule_frames({8: 50, 0: 41}, 25, "latest"), {0: 41, 8: 50})
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                schedule_frames({0: bad}, 25)


class ProjectedEntryTests(unittest.TestCase):
    def test_first_touch_interpolates_crossings_and_tangencies(self):
        self.assertEqual(first_projected_entry([(0, 0), (2, 0)], (0, 0), 1), 0.)
        self.assertEqual(first_projected_entry([(-2, 0), (-2, 0), (2, 0)], (0, 0), 1), 1.25)
        self.assertEqual(first_projected_entry([(-3, 1), (3, 1)], (0, 0), 1), .5)
        self.assertEqual(first_projected_entry([(-3, 0), (-1, 0)], (0, 0), 1), 1.)
        self.assertTrue(np.isinf(first_projected_entry([(3, 3), (4, 4)], (0, 0), 1)))

    def test_first_entry_interpolated_contact_is_on_boundary(self):
        paths = np.random.default_rng(415).normal(size=(200, 6, 2))
        hits = projected_hits(paths, (.1, -.3), .5)
        for path, hit in zip(paths, hits):
            t = first_projected_entry(path, (.1, -.3), .5)
            self.assertEqual(np.isfinite(t), hit)
            if hit and t > 0:
                j = min(4, int(t))
                p = path[j]+(t-j)*(path[j+1]-path[j])
                self.assertAlmostEqual(np.linalg.norm(p-(.1, -.3)), .5)

    def test_causal_scale_and_forecast_use_original_frame_times(self):
        tracker = ReplayAssociation("hybrid")
        for i in (0, 1, 4, 5, 7):
            bird = tracker.update([dict(bbox=(3*i, 4*i, 20, 20), conf=.8)], i, 25)[0]
        history = tracker.tracks[1].history
        path, scale = forecast_window(history, 25)
        np.testing.assert_allclose(path[0], (31, 38))
        np.testing.assert_allclose(path[5], bird["forecast"])
        self.assertAlmostEqual(scale, np.hypot(4, 25/4))
        with self.assertRaises(ValueError):
            forecast_window(list(reversed(history)), 25)
        with self.assertRaises(ValueError):
            forecast_window([(0, (0, 0))]*5, 25)

    def test_equal_group_weight_and_finite_sample_limit(self):
        fit = np.zeros((6, 2))
        groups = {"many": [fit]*19, "one": [fit+10]}
        model = ResidualPaths(groups, held_out="new")
        self.assertAlmostEqual(model.probability(fit, 1, (0, 0), 2), .5)
        self.assertIsNone(model.multiplier)
        with self.assertRaises(ValueError):
            ResidualPaths(groups, held_out="one")
        with self.assertRaises(ValueError):
            ResidualPaths({"a": []}, held_out="new")
        with self.assertRaises(ValueError):
            model.probability(fit, 0, (0, 0), 2)

    def test_group_maximum_uses_intermediate_positions(self):
        data = {i: np.zeros((2, 6, 2)) for i in range(9)}
        data[5][1, 2] = (6, 8)
        model = ResidualPaths(data, held_out="new")
        self.assertEqual(model.multiplier, 10)
        self.assertAlmostEqual(model.probability(np.zeros((6, 2)), 2, (6, 8), .1), 1/18)

    def test_intersection_between_frames_tangency_and_stops(self):
        paths = [[(-2, y), (2, y)] for y in (0, 1, 1.1)]
        paths += [[(2, 0), (2, 0)], [(0, 0), (0, 0)], [(2, 0), (3, 0)]]
        self.assertEqual(projected_hits(paths, (0, 0), 1).tolist(),
                         [True, True, False, False, True, False])

    def test_invalid_paths(self):
        for path in ([(0, 0)], [(0, 0), (np.nan, 1)]):
            with self.assertRaises(ValueError):
                projected_hits([path], (0, 0), 1)


class WarningTests(unittest.TestCase):
    @staticmethod
    def rows(*states):
        # A dash means the simulated slowdown is still held after a warning.
        return [dict(frame=i+1, time_s=i, curtailing=str(int(bool(s))),
                     threat_ids=s.replace("-", "")) for i, s in enumerate(states)]

    def test_review_batch_pools_hours_and_counts_late_misses(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import csv

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            columns = ["frame", "time_s", "curtailing", "threat_ids"]
            def write(name, states):
                with (folder / name).open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(self.rows(*states))
            write("quiet.csv", ["", "2", "-", "", "3", ""])
            write("early.csv", [""]*10 + ["1"] + [""]*10)
            write("late.csv", [""]*18 + ["1", "", ""])
            write("miss.csv", [""]*21)
            manifest = folder / "review.csv"
            header = "clip,site_day,log,kind,end_s,entry_s,track_id\n"
            rows = ("q,a,quiet.csv,quiet,5,,\n"
                    "e,a,early.csv,entry,20,20,1\n"
                    "l,b,late.csv,entry,20,20,1\n"
                    "m,b,miss.csv,entry,20,20,\n")
            manifest.write_text(header+rows)
            result = review_batch(manifest, 5)["pooled"]
            self.assertEqual((result["encounters"], result["misses"], result["late"], result["on_time"]),
                             (3, 1, 1, 1))
            self.assertEqual(result["false_starts_per_hour"], 1440)
            self.assertEqual(result["median_detected_lead_s"], 6)
            self.assertIsNone(result["serial_on_time"])
            for path in (folder/"early.csv", folder/"late.csv", folder/"miss.csv"):
                data = path.read_text().splitlines()
                path.write_text(data[0]+",process_ms\n"+"\n".join(line+",100" for line in data[1:]))
            timed = review_batch(manifest, 10)["pooled"]
            self.assertEqual((timed["on_time"], timed["serial_on_time"]), (1, 0))
            self.assertEqual(timed["serial_timed_encounters"], 3)
            manifest.write_text(header+rows+"dup,c,quiet.csv,quiet,5,,\n")
            with self.assertRaises(ValueError):
                review_batch(manifest, 5)

    def test_exact_start_included_entry_excluded(self):
        rows = self.rows("", "1", "1")
        rows[1]["time_s"], rows[2]["time_s"] = .1, 15.1
        self.assertEqual(score(rows, 15.1, 1)["lead_seconds"], 15)
        rows[1]["time_s"] = .099999
        self.assertTrue(score(rows, 15.1, 1)["missed"])

    def test_decimal_lead_threshold_for_both_clocks(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = folder / "review.csv"
            manifest.write_text("clip,site_day,log,kind,end_s,entry_s,track_id\n"
                                "a,station,run.csv,entry,16,15.2,1\n")
            for t, required, expected in ((15.1, .1, 1), (15.100001, .1, 0), (15.2, 1e-10, 0)):
                (folder / "run.csv").write_text("frame,time_s,curtailing,threat_ids,process_ms\n"
                                                f"1,0,0,,0\n2,{t},1,1,0\n3,16,0,,0\n")
                result = review_batch(manifest, required)["pooled"]
                self.assertEqual((result["on_time"], result["serial_on_time"]), (expected, expected))

    def test_serial_lead_accounts_for_backlog_and_idle_time(self):
        rows = self.rows("", "", "1", "", "")
        self.assertIsNone(score(rows, 4, 1)["serial_lead_s"])
        for row, cost in zip(rows, [1500, 1500, 250, 0, 0]):
            row["process_ms"] = cost
        result = score(rows, 4, 1)
        self.assertEqual(result["lead_seconds"], 2)
        self.assertEqual(result["serial_lead_s"], .75)
        rows[0]["process_ms"] = rows[1]["process_ms"] = 0
        self.assertEqual(score(rows, 4, 1)["serial_lead_s"], 1.75)
        rows[2]["process_ms"] = 2300
        self.assertEqual(score(rows, 4, 1)["serial_lead_s"], 0)
        rows[2]["process_ms"] = float("nan")
        with self.assertRaises(ValueError):
            score(rows, 4, 1)

    def test_wrong_bird_and_hold_do_not_count(self):
        result = score(self.rows("2", "-", "", "1"), entry=3, track=1)
        self.assertTrue(result["missed"])
        self.assertTrue(result["other_track_warned"])
        self.assertEqual(result["lead_seconds"], 0)

    def test_first_matching_warning_with_multiple_birds(self):
        result = score(self.rows("", "2", "1;2", "1", "-"), entry=3.5, track=1)
        self.assertEqual(result["lead_seconds"], 1.5)
        self.assertFalse(result["missed"])

    def test_missing_detection_counts_as_miss(self):
        self.assertTrue(score(self.rows("", "1", "-"), entry=2)["missed"])

    def test_only_warnings_in_the_forecast_window_count(self):
        rows = self.rows("1", *([""] * 17))
        self.assertTrue(score(rows, entry=17, track=1)["missed"])

    def test_count_starts_not_frames(self):
        result = score(self.rows("", "1", "1;2", "-", "", "3", "-"))
        self.assertEqual(result["false_starts"], 2)
        self.assertEqual(result["quiet_seconds"], 6)

    def test_reject_truncated_or_spliced_logs(self):
        with self.assertRaises(ValueError):
            score(self.rows("", ""), entry=2, track=1)
        with self.assertRaises(ValueError):
            score(self.rows("", "", "")[::2])


if __name__ == "__main__":
    unittest.main()
