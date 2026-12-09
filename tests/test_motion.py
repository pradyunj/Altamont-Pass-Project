import unittest

import numpy as np

from altamont.motion import MotionGate


def scene(square_x: int, still_x: int = 600):
    frame = np.full((360, 640, 3), 180, np.uint8)
    frame[100:120, still_x - 600 + 500:still_x - 600 + 520] = 30  # object that never moves
    frame[200:216, square_x:square_x + 16] = 30                    # object that moves
    return frame


class MotionGateTest(unittest.TestCase):
    def setUp(self):
        self.gate = MotionGate(min_moving=0.005, warmup_frames=5)
        for i in range(40):
            self.gate.update(scene(50 + 6 * i))
        self.moving = {"bbox": (50 + 6 * 39, 200, 16, 16), "name": "bird"}
        self.still = {"bbox": (500, 100, 20, 20), "name": "clock digit"}

    def test_keeps_moving_and_drops_still(self):
        kept = self.gate.keep([self.moving, self.still])
        self.assertEqual([b["name"] for b in kept], ["bird"])

    def test_passes_everything_during_warmup(self):
        gate = MotionGate(min_moving=0.005, warmup_frames=5)
        gate.update(scene(50))
        self.assertEqual(len(gate.keep([self.moving, self.still])), 2)


if __name__ == "__main__":
    unittest.main()
