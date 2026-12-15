"""Offline checks. No weights, camera, or serial connection needed."""
import unittest
from unittest.mock import patch

import numpy as np

from research import score
from model import motion_roi_birds, motion_windows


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


class WarningTests(unittest.TestCase):
    @staticmethod
    def rows(*states):
        # A dash means the simulated slowdown is still held after a warning.
        return [dict(frame=i+1, time_s=i, curtailing=str(int(bool(s))),
                     threat_ids=s.replace("-", "")) for i, s in enumerate(states)]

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
