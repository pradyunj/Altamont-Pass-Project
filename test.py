import csv
import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

import config
import main
from backend import CurtailSwitch, Turbine, compute_tortuosity, resize_frame, risk_score, time_to_collision
from frontend import Dashboard, delivered_results, render_paced, replay_panel
from model import analysis_rect, find_birds, motion_roi_birds, motion_windows, suppress_overlapping, tiled_birds
from research import (
    ASSOCIATION_MODES,
    ReplayAssociation,
    ResidualPaths,
    annotations,
    compare_crops,
    covered,
    crop_predictions,
    first_projected_entry,
    forecast_window,
    grid_windows,
    match_boxes,
    paced_replay,
    paced_tracker,
    paced_video,
    paired_clip_gain,
    projected_hits,
    review_batch,
    schedule_frames,
    score,
    score_identities,
    single_window,
    unmatched_labels,
)


class KinematicsTests(unittest.TestCase):
    def test_tortuosity_distinguishes_straight_and_looping_paths(self):
        straight = [(i * 10.0, 20.0) for i in range(8)]
        self.assertAlmostEqual(compute_tortuosity(straight), 1.0)
        loop = [(math.cos(a) * 40.0, math.sin(a) * 40.0) for a in np.linspace(0, 2 * math.pi, 16)]
        self.assertLess(compute_tortuosity(loop), 0.1)

    def test_time_to_collision_and_risk_score(self):
        cx, cy = config.TURBINE_CENTER
        r = config.ROTOR_RADIUS_PX
        self.assertEqual(time_to_collision(cx, cy, 0.0, 0.0), 0.0)
        self.assertAlmostEqual(time_to_collision(cx - r - 100.0, cy, 20.0, 0.0), 5.0)
        self.assertTrue(math.isinf(time_to_collision(cx - r - 100.0, cy, -20.0, 0.0)))

        target = {"protected": True}
        inside = {"distance": r - 5.0, "ttc": 0.0, "tortuosity": 0.9}
        self.assertEqual(risk_score(target, inside), 1.0)
        self.assertEqual(risk_score(None, None, curtailing=True), 0.75)

    def test_curtail_switch_and_turbine_response(self):
        switch = CurtailSwitch(hold_s=2.0)
        self.assertTrue(switch.update(True, 0.5))
        self.assertEqual(switch.events, 1)
        self.assertTrue(switch.update(False, 1.0))
        self.assertFalse(switch.update(False, 1.5))

        turbine = Turbine()
        turbine.set_feathered(True)
        for _ in range(10):
            turbine.step(0.5)
        self.assertGreater(turbine.pitch, config.PITCH_OPERATING_DEG)
        self.assertLess(turbine.rpm, config.NOMINAL_RPM)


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
        match_boxes([{"bbox": (20, 0, 16, 10), "conf": 0.7}], boxes, [(0, 0, 100, 100)] * 2, sizes)
        self.assertEqual(sizes, {
            "under16": {"labels": 1, "misses": 1},
            "16to31": {"labels": 1, "misses": 0},
            "32plus": {"labels": 1, "misses": 1},
        })

    def test_enclosed_vs_outside_match_breakdown(self):
        boxes = [(x, 0, x + 10, 10) for x in (0, 20, 40, 60)]
        birds = [{"bbox": (x, 0, 10, 10), "conf": 0.8} for x in (0, 20, 40)]
        baseline = unmatched_labels([birds[0], birds[2]], boxes)
        rows = {}
        match_boxes(birds[:2], boxes, [(0, 0, 45, 20)], baseline=baseline, breakdown=rows)
        self.assertEqual(rows["under16"]["enclosed"], {"labels": 2, "full_hits": 1, "merged_hits": 2, "gained": 1, "lost": 0})
        self.assertEqual(rows["under16"]["outside"], {"labels": 2, "full_hits": 1, "merged_hits": 0, "gained": 0, "lost": 1})

    def test_compact_motion_and_border_clamping(self):
        mask = np.zeros((720, 1280), np.uint8)
        mask[200:205, 200:320] = 255
        mask[400:412, 900:912] = 255
        left, top, right, bottom = single_window(mask)[0]
        self.assertTrue(left <= 900 < right and top <= 400 < bottom)
        self.assertEqual((right - left, bottom - top), (320, 320))

        border = np.zeros((720, 1280), np.uint8)
        border[-15:, -15:] = 255
        border[:5, :5] = 255
        self.assertEqual(single_window(border), [(960, 400, 1280, 720)])

    def test_skip_noise_and_camera_sweeps(self):
        mask = np.zeros((720, 1280), np.uint8)
        mask[10:12, 20:22] = 255
        self.assertEqual(single_window(mask), [])
        mask.fill(255)
        self.assertEqual(single_window(mask), [])


class IdentityTests(unittest.TestCase):
    @staticmethod
    def bird(track, x=0, **extra):
        return {"track_id": track, "bbox": (x, 0, 10, 10), "conf": 0.9, **extra}

    def test_gap_recovery_switch_and_terminal_loss(self):
        labels = {i: [(1, 0, 0, 10, 10)] for i in range(7)}
        out = {0: [self.bird(6)], 2: [self.bird(6)], 5: [self.bird(7)]}
        res = score_identities(labels, out)
        self.assertEqual((res["gaps"], res["fragments"], res["same_id_recoveries"]), (3, 2, 1))
        self.assertEqual((res["transitions"], res["switches"]), (2, 1))

    def test_reordered_labels_and_duplicate_forecast(self):
        a, b = (10, 0, 0, 10, 10), (20, 30, 0, 40, 10)
        labels = {i: [a, b] if i % 2 == 0 else [b, a] for i in range(14)}
        self.assertEqual(score_identities(labels, {}, history_frames=10)["eligible"], 0)
        dup = {**self.bird(4, forecast=(5, 5)), "conf": 0.5}
        out = {
            8: [dup, self.bird(2, 30, forecast=(38, 9)), self.bird(1)],
            9: [self.bird(1, 30), self.bird(2)],
        }
        res = score_identities(labels, out)
        self.assertEqual((res["eligible"], res["supported"], res["errors"]), (2, 1, [5.0]))
        self.assertEqual((res["matched"], res["switches"], res["unmatched_forecast_boxes"]), (4, 2, 1))

    def test_missing_annotation_breaks_continuity(self):
        labels = {i: [(1, 0, 0, 10, 10)] for i in range(14)}
        labels[7] = []
        out = {6: [self.bird(1)], 7: [self.bird(1, forecast=(5, 5))], 8: [self.bird(3)]}
        res = score_identities(labels, out)
        self.assertEqual((res["transitions"], res["eligible"], res["unmatched_forecast_boxes"]), (0, 0, 1))
        labels[7] = labels[6] * 2
        with self.assertRaises(ValueError):
            score_identities(labels, out)


class AssociationTests(unittest.TestCase):
    @staticmethod
    def bird(x, size=12, conf=0.8):
        return {"bbox": (x, 10, size, size), "conf": conf}

    def test_weak_boxes_need_two_observations_and_recent_strong_support(self):
        tracker = ReplayAssociation("hybrid", weak_floor=0.05)
        weak = self.bird(30, conf=0.1)
        self.assertEqual(tracker.update([weak], 0, 25), [])
        tracker.update([self.bird(30)], 1, 25)
        self.assertEqual(tracker.update([weak], 2, 25), [])
        tracker.update([self.bird(30)], 3, 25)
        for i in (4, 5):
            boxes = tracker.update([weak, {**weak, "bbox": (400, 0, 12, 12)}], i, 25)
            self.assertEqual([b["track_id"] for b in boxes], [1])
        self.assertEqual(tracker.update([weak], 6, 25), [])
        self.assertEqual(tracker.next_id, 2)

    def test_strong_assignment_precedes_weak_and_respects_floor(self):
        tracker = ReplayAssociation("hybrid", weak_floor=0.05)
        for i in range(4):
            tracker.update([self.bird(30), self.bird(110)], i, 25)
        boxes = [self.bird(30, conf=0.11), self.bird(40), self.bird(110, conf=0.05)]
        out = tracker.update(boxes, 4, 25)
        self.assertEqual([(b["track_id"], b["conf"]) for b in out], [(1, 0.8)])
        self.assertIn("forecast", out[0])
        out = tracker.update([self.bird(110, conf=0.25)], 5, 25)
        self.assertEqual(out[0]["track_id"], 2)
        self.assertIn("forecast", out[0])
        for i in range(6, 20):
            tracker.update([], i, 25)
        self.assertEqual(tracker.last_strong, {})

    def test_unique_fast_start_only_links_adjacent_singletons(self):
        cases = [
            ([0], [90], 1, [1]), ([0], [101], 1, [2]), ([0], [90], 2, [2]),
            ([0], [80, 90], 1, [2, 3]), ([0, 10], [90], 1, [3]), ([0], [90, 4], 1, [2, 1]),
        ]
        for previous, current, step, expected in cases:
            tracker = ReplayAssociation("hybrid", start_radius=100)
            tracker.update([self.bird(x) for x in previous], 0, 25)
            out = tracker.update([self.bird(x) for x in current], step, 25)
            self.assertEqual([b["track_id"] for b in out], expected)
        tracker = ReplayAssociation("hybrid", start_radius=100)
        tracker.update([self.bird(0)], 0, 25)
        self.assertEqual(tracker.update([self.bird(60, 36)], 1, 25)[0]["track_id"], 2)

    def test_invalid_secondary_match_configuration(self):
        for mode, opts in [
            ("base", {"weak_floor": 0.1}),
            ("overlap", {"start_radius": 100}),
            ("hybrid", {"weak_floor": 0.25}),
            ("hybrid", {"weak_floor": 0}),
            ("hybrid", {"start_radius": float("nan")}),
        ]:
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

    def test_gap_expiration_and_unique_ids(self):
        for mode in ASSOCIATION_MODES:
            tracker = ReplayAssociation(mode)
            identity = tracker.update([self.bird(20)], 0, 25)[0]["track_id"]
            tracker.update([], 1, 25)
            self.assertEqual(tracker.update([self.bird(24)], 2, 25)[0]["track_id"], identity)
            self.assertNotEqual(tracker.update([self.bird(24)], 16, 25)[0]["track_id"], identity)

        tracker = ReplayAssociation("hybrid")
        tracker.update([self.bird(20)], 0, 25)
        out = tracker.update([self.bird(23), self.bird(24)], 1, 25)
        self.assertEqual(len({b["track_id"] for b in out}), 2)

    def test_overlap_recovery_and_ambiguity_guards(self):
        for mode, expected in (("hybrid", 2), ("overlap", 1)):
            tracker = ReplayAssociation(mode)
            tracker.update([self.bird(0, 300)], 0, 25)
            self.assertEqual(tracker.update([self.bird(90, 300)], 1, 25)[0]["track_id"], expected)

        for old, new, frame in [([0, 180], [90], 1), ([90], [0, 180], 1), ([0], [90], 3), ([0], [120], 1)]:
            tracker = ReplayAssociation("overlap")
            tracker.update([self.bird(x, 300) for x in old], 0, 25)
            ids = [b["track_id"] for b in tracker.update([self.bird(x, 300) for x in new], frame, 25)]
            self.assertTrue(all(k > len(old) for k in ids))
            self.assertEqual(len(set(ids)), len(ids))

        tracker = ReplayAssociation("overlap")
        tracker.update([self.bird(0, 300), self.bird(90, 300)], 0, 25)
        for i in (1, 2):
            tracker.update([self.bird(0, 300)], i, 25)
        self.assertEqual(tracker.update([self.bird(90, 300)], 3, 25)[0]["track_id"], 1)

        tracker = ReplayAssociation("overlap")
        tracker.update([self.bird(0, 300)], 0, 25)
        birds = tracker.update([self.bird(90, 300), self.bird(2, 300)], 1, 25)
        self.assertEqual([b["track_id"] for b in birds], [2, 1])

    def test_competing_tracks_follow_direction_when_order_flips(self):
        tracker = ReplayAssociation("hybrid")
        for i in range(5):
            dets = sorted([self.bird(5 * i), self.bird(32 - 5 * i)], key=lambda b: b["bbox"])
            out = tracker.update(dets, i, 25)
        self.assertEqual([b["track_id"] for b in out], [2, 1])


class ReplayTests(unittest.TestCase):
    def test_pilot_size_and_confidence_are_local_to_call(self):
        pilot = Mock(names={0: "bird"})
        pilot.predict.return_value = [Mock(boxes=[])]
        frame = np.zeros((320, 320, 3), np.uint8)
        low = paced_tracker("weak").weak_floor
        self.assertEqual(paced_tracker("fast-start").start_radius, 100)

        find_birds(pilot, False, frame, pilot_size=512, pilot_confidence=low)
        find_birds(pilot, False, frame)
        self.assertEqual([c.kwargs["conf"] for c in pilot.predict.call_args_list], [0.05, config.DETECTOR_CONFIDENCE])
        self.assertEqual([c.kwargs["imgsz"] for c in pilot.predict.call_args_list], [512, 320])

        with self.assertRaises(ValueError):
            find_birds(pilot, False, frame, pilot_confidence=low)
        with self.assertRaises(ValueError):
            paced_tracker("unknown")

        stock = Mock(names={14: "bird"})
        with self.assertRaises(ValueError):
            find_birds(stock, True, frame, pilot_size=832)
        stock.predict.assert_not_called()

    def test_box_matching_and_crop_merging(self):
        boxes = [(10, 20, 30, 40)]
        half = {"bbox": (10, 20, 10, 20), "conf": 0.8}
        self.assertEqual(match_boxes([half, half], boxes), (1, 1, 0))
        self.assertEqual(match_boxes([half], []), (0, 1, 0))
        self.assertEqual(match_boxes([], boxes), (0, 0, 1))

        three = [(0, 0, 10, 10), (2, 0, 12, 10), (40, 0, 50, 10)]
        bird = {"bbox": (2, 0, 10, 10), "conf": 0.9}
        self.assertEqual(match_boxes([bird], three, [(0, 0, 10, 10)] * 2), (1, 0, 2, 1, 1))

        image = np.zeros((80, 160, 3), np.uint8)
        full = [{"bbox": (100, 45, 12, 12), "conf": 0.6}]
        merged = crop_predictions(image, full, [(90, 40, 150, 80)], lambda _: [{"bbox": (10, 5, 12, 12), "conf": 0.9}])
        self.assertEqual(merged, [{"bbox": (100, 45, 12, 12), "conf": 0.9}])

    def test_paired_clip_gain_and_numeric_sampling(self):
        rows = [{"new": [5, 1, 5], "old": [3, 0, 7]}, {"new": [0, 4, 0], "old": [0, 1, 0]}]
        gain = paired_clip_gain(rows, "new", "old")
        self.assertEqual((gain["recall_gain_pp"], gain["extra_unmatched"], gain["improved_clips"]), (20.0, 4, 1))

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("a_10", "a_2", "a_9", "b_3"):
                (folder / f"{name}.png").touch()
            with patch("research.read_sample", return_value=(None, [])):
                selected = [(c, i) for c, i, _, _ in annotations(folder, 2)]
            self.assertEqual(selected, [("a", 2), ("a", 10), ("b", 3)])


class GridTests(unittest.TestCase):
    def test_rotating_grid_and_crop_comparison(self):
        windows = [(0, 0, 320, 320), (45, 49, 565, 460), (60, 80, 400, 400)]
        locations = set()
        for phase in range(12):
            grid = list(grid_windows(windows, (720, 1280), phase))
            locations.add(grid[0][:2])
            for (x, y, u, v), (a, b, c, d) in zip(grid, windows):
                self.assertEqual((u - x, v - y), (c - a, d - b))
                self.assertTrue(0 <= x < u <= 1280 and 0 <= y < v <= 720)
        self.assertEqual(len(locations), 12)
        self.assertEqual(covered([(0, 0, 20, 10), (60, 60, 110, 90)], [(0, 0, 100, 100)] * 2), 1)

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mask = np.zeros((720, 1280), np.uint8)
            cv2.imwrite(str(folder / "quiet_0.png"), mask)
            with self.assertRaises(FileNotFoundError):
                compare_crops(folder)
            (folder / "quiet_0.txt").write_text("20 20 30 30")
            mask[20:30, 20:30] = 255
            cv2.imwrite(str(folder / "moving_1.png"), mask)
            (folder / "moving_1.txt").write_text("20 20 30 30")
            res = compare_crops(folder)
            self.assertEqual((res["boxes"], res["motion"], res["crops_per_method"]), (2, 1, 1))
            self.assertAlmostEqual(res["grid_mean"], 1 / 12)


class TelemetryFileTests(unittest.TestCase):
    def test_existing_log_stops_before_opening_video(self):
        with TemporaryDirectory() as tmp, patch("main.available_trackers", return_value=["MIL"]), \
                patch("main.open_video") as capture:
            log = Path(tmp) / "flight.csv"
            log.write_bytes(b"keep me")
            with self.assertRaisesRegex(SystemExit, "Log already exists"):
                main.process_video(Mock(tracker="MIL", log=log))
            capture.assert_not_called()
            self.assertEqual(log.read_bytes(), b"keep me")

    def test_two_runs_cannot_claim_same_log_and_fresh_log_closes(self):
        with TemporaryDirectory() as tmp, patch("main.available_trackers", return_value=["MIL"]), \
                patch("main.open_video") as capture, patch("main.FrameClock"), \
                patch("main.load_model") as load, patch("main.Monitor") as monitor:
            log = Path(tmp) / "flight.csv"
            args = Mock(tracker="MIL", log=log, source="flight.mp4", turbine=None, pick_turbine=False, model="det.pt", serial=None)
            load.side_effect = lambda _: (log.write_text("first recording"), (Mock(), False))[1]
            with self.assertRaisesRegex(SystemExit, "Log already exists"):
                main.process_video(args)
            capture.return_value.release.assert_called_once()
            monitor.assert_not_called()
            self.assertEqual(log.read_text(), "first recording")

        with TemporaryDirectory() as tmp, patch("main.available_trackers", return_value=["MIL"]), \
                patch("main.open_video") as capture, patch("main.FrameClock"), \
                patch("main.load_model", return_value=(Mock(), False)), patch("main.Monitor"), \
                patch("builtins.print"):
            log = Path(tmp) / "new" / "flight.csv"
            args = Mock(tracker="MIL", log=log, source="flight.mp4", turbine=None, pick_turbine=False, headless=True, serial=None, stabilize=False)
            capture.return_value.read.return_value = (False, None)
            main.process_video(args)
            self.assertEqual(log.read_text().strip().split(","), main.CSV_COLUMNS)


class DisplayGeometryTests(unittest.TestCase):
    def test_fitted_image_bounds_and_coordinate_mapping(self):
        for height, width, rect in [
            (480, 640, (160, 0, 960, 720)),
            (600, 1600, (0, 120, 1280, 480)),
            (720, 1280, (0, 0, 1280, 720)),
        ]:
            image = np.full((height, width, 3), 123, np.uint8)
            self.assertEqual(analysis_rect(image.shape), rect)
            scaled = resize_frame(image)
            x, y, w, h = rect
            self.assertEqual(scaled.shape, (720, 1280, 3))
            self.assertTrue(np.all(scaled[y : y + h, x : x + w] == 123))
            self.assertEqual(np.count_nonzero(scaled), w * h * 3)

        src = np.zeros((480, 640, 3), np.uint8)
        mask = np.zeros((720, 1280), np.uint8)
        mask[0:8, 8:16] = 255
        mask[690:700, 1090:1100] = 255
        target = {"bbox": (1090, 690, 15, 15), "conf": 0.9}
        with patch("model.find_birds", side_effect=[[], [{**target, "bbox": (300, 300, 10, 10)}]]) as find:
            self.assertEqual(motion_roi_birds(None, False, src, mask, mask), [target])
            self.assertEqual(find.call_count, 2)
        with patch("model.find_birds", return_value=[{**target, "bbox": (620, 460, 10, 10)}]):
            self.assertEqual(tiled_birds(None, False, src), [target])

    def test_dashboard_brackets_stay_centered(self):
        for scale in (1, 2):
            view = Dashboard(scale=scale)
            x, y, w, h = view._bracket_box((118, 93, 8, 10))
            self.assertEqual((w, h), (36, 36))
            np.testing.assert_allclose([x + w / 2, y + h / 2], view._to_view(122, 98))
            cx, cy = view._to_view(640, 360)
            self.assertAlmostEqual(view._to_view(890, 360)[0] - cx, view._to_view(640, 610)[1] - cy)


class CropTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((720, 1280), np.uint8)

    def test_motion_windows_spacing_limits_and_native_merge(self):
        for x, size in [(310, 20), (355, 16), (392, 12), (1100, 5)]:
            self.mask[300 : 300 + size, x : x + size] = 255
        windows = motion_windows(self.mask, self.mask.shape)
        self.assertEqual(len(windows), 2)
        for x in (310, 355, 392, 1100):
            self.assertTrue(any(l <= x and r >= x + 5 and t <= 300 < b for l, t, r, b in windows))

        self.mask.fill(0)
        for y, x in [(0, 0), (0, 1270), (710, 0), (710, 1270)]:
            self.mask[y : y + 10, x : x + 10] = 255
        self.assertEqual(len(motion_windows(self.mask, self.mask.shape)), 3)

        self.mask.fill(0)
        self.mask[-10:, -10:] = 255
        source = np.zeros((1440, 2560, 3), np.uint8)
        full = {"bbox": (1270, 710, 8, 8), "conf": 0.5}
        crop = {"bbox": (300, 300, 16, 16), "conf": 0.9}
        with patch("model.find_birds", side_effect=[[full], [crop]]):
            self.assertEqual(motion_roi_birds(None, False, source, self.mask, self.mask), [{**full, "conf": 0.9}])


class PacedReplayTests(unittest.TestCase):
    def test_delivered_results_panel_and_render_guard(self):
        sample = {"frame": 0, "lag_ms": 40, "tracks": [{"id": 1}]}
        empty = {"frame": 2, "lag_ms": 41, "tracks": []}
        late = {"frame": 6, "lag_ms": 200, "tracks": [{"id": 2}]}
        replay = {"timeline": [sample, empty, late], "frames": 12, "fps": 25, "forecast_frames": 5}
        self.assertEqual(list(delivered_results(replay)), [None] + [sample] * 3 + [empty] * 3 + [None] * 5)

        a, b = {"frame": 0, "lag_ms": 42}, {"frame": 1, "lag_ms": 35}
        self.assertEqual(list(delivered_results({"timeline": [a, b], "frames": 4, "fps": 25, "forecast_frames": 5})), [None, None, b, b])

        track = {"id": 3, "xywh": [0, 5, 45, 32], "confidence": 0.86, "forecast_xy": [-14, 30]}
        row = {"frame": 0, "lag_ms": 40, "tracks": [track]}
        meta = {"fps": 25, "frames": 7, "forecast_frames": 5, "size": 640, "policy": "latest"}
        image, history = np.zeros((96, 80, 3), np.uint8), {}
        for i, visible in enumerate([None, row, row]):
            self.assertEqual(replay_panel(image, meta, i, visible, history).shape, (900, 1600, 3))
        self.assertEqual(len(history[3]), 1)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.mp4"
            path.write_bytes(b"unchanged")
            with self.assertRaises(ValueError):
                render_paced(path, {}, path)
            self.assertEqual(path.read_bytes(), b"unchanged")

    def run_clock(self, policy, costs, grab_ms=0, retrieve_ms=0):
        now, events = 0.0, []
        cap = Mock()

        def advance(seconds):
            nonlocal now
            now += seconds

        cap.grab.side_effect = lambda: (events.append(now), advance(grab_ms / 1000.0), True)[2]
        cap.retrieve.side_effect = lambda: (advance(retrieve_ms / 1000.0), (True, len(events) - 1))[1]

        def process(image, index):
            self.assertEqual(index, image)
            advance(costs[index] / 1000.0)
            return image

        outputs, lag = paced_replay(cap, len(costs), 25, policy, process, clock=lambda: now, wait=advance)
        self.assertTrue(all(t >= i / 25.0 for i, t in enumerate(events)))
        return list(outputs), list(lag.values())

    def test_paced_policies_causality_and_video_export(self):
        frames, times = self.run_clock("latest", [105, 20, 20, 20, 20], 6, 3)
        self.assertEqual(frames, [0, 3, 4])
        np.testing.assert_allclose(times, [114, 35, 29])

        for policy in ("fifo", "alternate", "latest"):
            a, _ = self.run_clock(policy, [45, 56, 23, 20, 18])
            b, _ = self.run_clock(policy, [45, 56, 23, 240, 900])
            self.assertEqual([i for i in a if i <= 3], [i for i in b if i <= 3])

        with TemporaryDirectory() as tmp:
            path, weights = Path(tmp) / "bird.avi", Path(tmp) / "bird.pt"
            path.touch()
            weights.write_bytes(b"test")
            cap = Mock()
            image = np.zeros((100, 200, 3), np.uint8)
            cap.get.side_effect = lambda key: 25 if key == cv2.CAP_PROP_FPS else 6
            cap.read.return_value = (True, image)
            detector = Mock(names={0: "bird"})
            bird = {"bbox": (np.int64(20), 30, 10, 10), "conf": 0.9}

            def play(_src, count, fps, policy, process):
                self.assertEqual((count, fps, policy), (6, 25, "latest"))
                return {i: process(image, i) for i in range(6)}, {i: 50 * i for i in range(6)}

            with patch.dict(sys.modules, torch=Mock()), patch("cv2.VideoCapture", return_value=cap), \
                    patch("model.load_model", return_value=(detector, False)), \
                    patch("model.find_birds", return_value=[bird]), patch("research.paced_replay", play):
                result = paced_video(path, weights)
            timeline = json.loads(json.dumps(result))["timeline"]
            self.assertEqual(result["processed"], 6)
            self.assertNotIn("forecast_xy", timeline[3]["tracks"][0])
            self.assertEqual(timeline[5]["tracks"][0]["remaining_ms"], -50.0)
            np.testing.assert_allclose(timeline[5]["tracks"][0]["forecast_xy"], (25.0, 35.0))

        with patch("model.load_model") as load:
            with self.assertRaises(ValueError):
                paced_video(Path("webcam"), Path("unused.pt"))
            load.assert_not_called()

    def test_origins_keep_unprocessed_frames(self):
        labels = {i: [("A", 4 * i, 0, 4 * i + 10, 10)] for i in range(15)}
        rows = []
        res = score_identities(labels, {8: [{"track_id": 1, "bbox": (32, 0, 10, 10), "conf": 0.9, "forecast": (57, 5)}]}, origins=rows)
        self.assertEqual((res["eligible"], res["supported"]), (2, 1))
        self.assertEqual(rows[0]["error"], 0.0)
        self.assertIsNone(rows[1]["error"])


class SchedulingTests(unittest.TestCase):
    def test_backlog_policies_and_validation(self):
        costs = {5: 120, 6: 60, 7: 80, 8: 60, 9: 40}
        self.assertEqual(schedule_frames(costs, 25), {5: 120, 6: 140, 7: 180, 8: 200, 9: 200})
        self.assertEqual(schedule_frames(costs, 25, "latest"), {5: 120, 8: 60, 9: 60})
        self.assertEqual(schedule_frames(costs, 25, "drop"), {5: 120, 8: 60})
        self.assertEqual(schedule_frames(costs, 25, "alternate"), {5: 120, 7: 120, 9: 80})
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                schedule_frames({0: bad}, 25)


class ProjectedEntryTests(unittest.TestCase):
    def test_disk_intersection_and_first_entry_interpolation(self):
        self.assertEqual(first_projected_entry([(0, 0), (2, 0)], (0, 0), 1), 0.0)
        self.assertEqual(first_projected_entry([(-2, 0), (-2, 0), (2, 0)], (0, 0), 1), 1.25)
        self.assertEqual(first_projected_entry([(-3, 1), (3, 1)], (0, 0), 1), 0.5)
        self.assertTrue(np.isinf(first_projected_entry([(3, 3), (4, 4)], (0, 0), 1)))

        paths = np.random.default_rng(415).normal(size=(150, 6, 2))
        hits = projected_hits(paths, (0.1, -0.3), 0.5)
        for path, hit in zip(paths, hits):
            t = first_projected_entry(path, (0.1, -0.3), 0.5)
            self.assertEqual(np.isfinite(t), hit)
            if hit and t > 0:
                j = min(4, int(t))
                p = path[j] + (t - j) * (path[j + 1] - path[j])
                self.assertAlmostEqual(np.linalg.norm(p - (0.1, -0.3)), 0.5)

    def test_forecast_window_and_residual_paths(self):
        tracker = ReplayAssociation("hybrid")
        for i in (0, 1, 4, 5, 7):
            bird = tracker.update([{"bbox": (3 * i, 4 * i, 20, 20), "conf": 0.8}], i, 25)[0]
        path, scale = forecast_window(tracker.tracks[1].history, 25)
        np.testing.assert_allclose(path[0], (31, 38))
        np.testing.assert_allclose(path[5], bird["forecast"])
        self.assertAlmostEqual(scale, np.hypot(4, 25 / 4))

        fit = np.zeros((6, 2))
        groups = {"many": [fit] * 19, "one": [fit + 10]}
        res = ResidualPaths(groups, held_out="new")
        self.assertAlmostEqual(res.probability(fit, 1, (0, 0), 2), 0.5)
        self.assertIsNone(res.multiplier)

        data = {i: np.zeros((2, 6, 2)) for i in range(9)}
        data[5][1, 2] = (6, 8)
        calibrated = ResidualPaths(data, held_out="new")
        self.assertEqual(calibrated.multiplier, 10)
        self.assertAlmostEqual(calibrated.probability(np.zeros((6, 2)), 2, (6, 8), 0.1), 1 / 18)


class WarningTests(unittest.TestCase):
    @staticmethod
    def rows(*states):
        return [
            {"frame": i + 1, "time_s": i, "curtailing": str(int(bool(s))), "threat_ids": s.replace("-", "")}
            for i, s in enumerate(states)
        ]

    def test_review_batch_and_decimal_lead_thresholds(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cols = ["frame", "time_s", "curtailing", "threat_ids"]

            def write(name, states):
                with (folder / name).open("w", newline="") as s:
                    w = csv.DictWriter(s, fieldnames=cols)
                    w.writeheader()
                    w.writerows(self.rows(*states))

            write("quiet.csv", ["", "2", "-", "", "3", ""])
            write("early.csv", [""] * 10 + ["1"] + [""] * 10)
            write("late.csv", [""] * 18 + ["1", "", ""])
            write("miss.csv", [""] * 21)

            manifest = folder / "review.csv"
            header = "clip,site_day,log,kind,end_s,entry_s,track_id\n"
            body = "q,a,quiet.csv,quiet,5,,\ne,a,early.csv,entry,20,20,1\nl,b,late.csv,entry,20,20,1\nm,b,miss.csv,entry,20,20,\n"
            manifest.write_text(header + body)
            pooled = review_batch(manifest, 5)["pooled"]
            self.assertEqual((pooled["encounters"], pooled["misses"], pooled["late"], pooled["on_time"]), (3, 1, 1, 1))
            self.assertEqual(pooled["false_starts_per_hour"], 1440)

            manifest.write_text("clip,site_day,log,kind,end_s,entry_s,track_id\na,station,run.csv,entry,16,15.2,1\n")
            for t, required, expected in ((15.1, 0.1, 1), (15.100001, 0.1, 0), (15.2, 1e-10, 0)):
                (folder / "run.csv").write_text(
                    f"frame,time_s,curtailing,threat_ids,process_ms\n1,0,0,,0\n2,{t},1,1,0\n3,16,0,,0\n"
                )
                res = review_batch(manifest, required)["pooled"]
                self.assertEqual((res["on_time"], res["serial_on_time"]), (expected, expected))

    def test_serial_backlog_and_warning_attribution(self):
        rows = self.rows("", "", "1", "", "")
        for row, cost in zip(rows, [1500, 1500, 250, 0, 0]):
            row["process_ms"] = cost
        res = score(rows, 4, 1)
        self.assertEqual((res["lead_seconds"], res["serial_lead_s"]), (2, 0.75))

        wrong = score(self.rows("2", "-", "", "1"), entry=3, track=1)
        self.assertTrue(wrong["missed"] and wrong["other_track_warned"])
        self.assertEqual(score(self.rows("", "2", "1;2", "1", "-"), entry=3.5, track=1)["lead_seconds"], 1.5)
        self.assertEqual(score(self.rows("", "1", "1;2", "-", "", "3", "-"))["false_starts"], 2)

        with self.assertRaises(ValueError):
            score(self.rows("", ""), entry=2, track=1)

    def test_suppress_overlapping_keeps_highest_confidence_non_overlapping(self):
        candidates = [
            {"bbox": (10, 10, 20, 20), "conf": 0.42},
            {"bbox": (11, 11, 20, 20), "conf": 0.91},
            {"bbox": (80, 80, 18, 18), "conf": 0.65},
        ]
        self.assertEqual([b["conf"] for b in suppress_overlapping(candidates)], [0.91, 0.65])


if __name__ == "__main__":
    unittest.main()
