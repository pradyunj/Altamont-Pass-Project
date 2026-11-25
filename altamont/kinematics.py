import math
from collections import deque

import cv2
import numpy as np

from altamont import config


def compute_tortuosity(points) -> float:
    if len(points) < config.TORTUOSITY_MIN_POINTS:
        return 1.0

    pts = np.array(points)
    path_length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    if path_length < 1e-6:
        return 1.0

    straight_line = np.linalg.norm(pts[-1] - pts[0])
    return min(1.0, float(straight_line / path_length))


def time_to_collision(x: float, y: float, vx: float, vy: float) -> float:
    rel_x = x - config.TURBINE_CENTER[0]
    rel_y = y - config.TURBINE_CENTER[1]

    c = rel_x ** 2 + rel_y ** 2 - config.ROTOR_RADIUS_PX ** 2
    if c <= 0:
        return 0.0

    a = vx ** 2 + vy ** 2
    b = 2 * (rel_x * vx + rel_y * vy)
    if a < 1e-9 or b >= 0:
        return math.inf

    disc = b ** 2 - 4 * a * c
    if disc < 0:
        return math.inf

    return (-b - math.sqrt(disc)) / (2 * a)


def is_threat(protected: bool, flight: dict) -> bool:
    if not protected:
        return False
    if flight["distance"] <= config.ROTOR_RADIUS_PX:
        return True
    return flight["tortuosity"] >= config.TORTUOSITY_THRESHOLD and flight["ttc"] <= config.TTC_CRITICAL_S


class FlightPath:
    def __init__(self):
        self.trail = deque(maxlen=config.TORTUOSITY_WINDOW)
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.eye(4, dtype=np.float32)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32)
        self.started = False
        self.missed_time = 0.0

    def reset(self):
        self.trail.clear()
        self.started = False
        self.missed_time = 0.0

    def lost(self, dt: float):
        self.missed_time += dt
        if self.missed_time > config.LOST_TARGET_S:
            self.reset()

    def update(self, cx: float, cy: float, dt: float) -> dict:
        dt += self.missed_time
        self.missed_time = 0.0
        self.kf.transitionMatrix[0, 2] = dt
        self.kf.transitionMatrix[1, 3] = dt

        measurement = np.array([[cx], [cy]], np.float32)
        if not self.started:
            self.kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
            self.kf.errorCovPost = np.eye(4, dtype=np.float32)
            self.started = True

        self.kf.predict()
        x, y, vx, vy = self.kf.correct(measurement).ravel().tolist()
        self.trail.append((x, y))

        return {
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "tortuosity": compute_tortuosity(self.trail),
            "ttc": time_to_collision(x, y, vx, vy),
            "distance": math.hypot(x - config.TURBINE_CENTER[0], y - config.TURBINE_CENTER[1]),
        }


class CurtailSwitch:
    def __init__(self, hold_s: float = config.CURTAIL_HOLD_S):
        self.hold_s = hold_s
        self.hold_left = 0.0
        self.events = 0

    def update(self, threat: bool, dt: float) -> bool:
        if threat:
            if self.hold_left <= 0:
                self.events += 1
            self.hold_left = self.hold_s
        else:
            self.hold_left = max(0.0, self.hold_left - dt)
        return self.hold_left > 0
