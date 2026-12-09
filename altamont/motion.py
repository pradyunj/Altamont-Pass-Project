import cv2
import numpy as np

from altamont import config


class MotionGate:
    """Keeps only detections that are moving. A bird that can hit a blade is flying; most false alarms
    (trees, poles, on-screen clocks, perched birds) stand still. Learns the background from recent frames."""

    def __init__(self, min_moving: float = None, warmup_frames: int = None, var_threshold: float = None):
        var_threshold = config.MOTION_VAR_THRESHOLD if var_threshold is None else var_threshold
        self.subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=var_threshold, detectShadows=False)
        self.min_moving = config.MOTION_MIN_SHARE if min_moving is None else min_moving
        self.warmup = config.MOTION_WARMUP_FRAMES if warmup_frames is None else warmup_frames
        self.frames = 0
        self.mask = None

    def update(self, frame):
        self.frames += 1
        self.mask = self.subtractor.apply(frame)
        return self.mask

    def moving_share(self, bbox) -> float:
        x, y, w, h = (int(v) for v in bbox)
        pad = max(2, int(0.25 * max(w, h)))
        height, width = self.mask.shape[:2]
        region = self.mask[max(0, y - pad):min(height, y + h + pad), max(0, x - pad):min(width, x + w + pad)]
        if region.size == 0:
            return 0.0
        return float(np.count_nonzero(region)) / region.size

    def keep(self, birds: list) -> list:
        """Drop detections that aren't moving in the latest frame given to update()."""
        if self.mask is None or self.frames <= self.warmup:
            return birds
        return [bird for bird in birds if self.moving_share(bird["bbox"]) >= self.min_moving]

    def filter(self, frame, birds: list) -> list:
        self.update(frame)
        return self.keep(birds)
