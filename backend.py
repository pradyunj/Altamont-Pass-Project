import math
import time
from collections import deque

import cv2
import numpy as np

import config
from model import BirdTracker, analysis_rect, bbox_center

CSV_COLUMNS = [
    "frame", "time_s", "object", "conf", "x", "y", "vx", "vy",
    "tortuosity", "ttc_s", "risk", "curtailing", "pitch_deg", "rpm", "process_ms",
    "track_id", "visible_count", "threat_ids", "detected", "confirmed",
]


def compute_tortuosity(points) -> float:
    if len(points) < config.TORTUOSITY_MIN_POINTS:
        return 1.0
    pts = np.asarray(points)
    path_length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    if path_length < 1e-6:
        return 1.0
    return min(1.0, float(np.linalg.norm(pts[-1] - pts[0]) / path_length))


def time_to_collision(x: float, y: float, vx: float, vy: float) -> float:
    rx = x - config.TURBINE_CENTER[0]
    ry = y - config.TURBINE_CENTER[1]
    c = rx * rx + ry * ry - config.ROTOR_RADIUS_PX ** 2
    if c <= 0:
        return 0.0

    a = vx * vx + vy * vy
    b = 2.0 * (rx * vx + ry * vy)
    if a < 1e-9 or b >= 0:
        return math.inf

    disc = b * b - 4.0 * a * c
    return (-b - math.sqrt(disc)) / (2.0 * a) if disc >= 0 else math.inf


def is_threat(protected: bool, flight: dict) -> bool:
    if not protected:
        return False
    if flight["distance"] <= config.ROTOR_RADIUS_PX:
        return True
    return flight["tortuosity"] >= config.TORTUOSITY_THRESHOLD and flight["ttc"] <= config.TTC_CRITICAL_S


def risk_score(target, flight, curtailing: bool = False) -> float:
    if target is None or flight is None:
        score = 0.0
    elif not target["protected"]:
        score = 0.1
    elif flight["distance"] <= config.ROTOR_RADIUS_PX:
        score = 1.0
    elif math.isinf(flight["ttc"]):
        score = 0.2
    else:
        urgency = max(0.0, min(1.0, 1.0 - flight["ttc"] / config.TTC_WARNING_S))
        score = 0.35 + 0.65 * urgency
        if flight["tortuosity"] < config.TORTUOSITY_THRESHOLD:
            score *= 0.6
    return max(score, 0.75) if curtailing else score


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


class Turbine:
    def __init__(self):
        self.pitch = config.PITCH_OPERATING_DEG
        self.target_pitch = config.PITCH_OPERATING_DEG
        self.rpm = config.NOMINAL_RPM

    def set_feathered(self, feathered: bool):
        self.target_pitch = config.PITCH_FEATHERED_DEG if feathered else config.PITCH_OPERATING_DEG

    def step(self, dt: float):
        rate = (self.target_pitch - self.pitch) / config.PITCH_TIME_CONSTANT_S
        rate = max(-config.PITCH_RATE_MAX_DEG_S, min(config.PITCH_RATE_MAX_DEG_S, rate))
        self.pitch = max(config.PITCH_OPERATING_DEG, min(config.PITCH_FEATHERED_DEG, self.pitch + rate * dt))

        span = config.PITCH_FEATHERED_DEG - config.PITCH_OPERATING_DEG
        feathered = (self.pitch - config.PITCH_OPERATING_DEG) / span
        target_rpm = config.NOMINAL_RPM - feathered * (config.NOMINAL_RPM - config.FEATHERED_RPM)
        self.rpm += (target_rpm - self.rpm) * (1.0 - math.exp(-dt / config.ROTOR_TIME_CONSTANT_S))


class SerialLink:
    def __init__(self, port: str = config.SERIAL_PORT, baudrate: int = config.SERIAL_BAUDRATE):
        import serial
        self.ser = serial.Serial(port, baudrate, timeout=0.1)
        self.last_sent = None

    def send_pitch(self, degrees: float):
        if degrees != self.last_sent:
            self.ser.write(f"PITCH:{degrees:.1f}\n".encode())
            self.last_sent = degrees

    def close(self):
        self.ser.close()


def open_video(source: str):
    if source == "webcam":
        source = "0"
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        print(f"Error opening video {source}. Check the path or camera permissions.")
        return None
    return cap


def video_fps(cap) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if fps > 0 and not math.isnan(fps) else config.DEFAULT_FPS


def resize_frame(frame):
    if frame.shape[1] == config.FRAME_WIDTH and frame.shape[0] == config.FRAME_HEIGHT:
        return frame
    x, y, width, height = analysis_rect(frame.shape)
    fitted = cv2.resize(frame, (width, height))
    if (width, height) == (config.FRAME_WIDTH, config.FRAME_HEIGHT):
        return fitted
    return cv2.copyMakeBorder(
        fitted,
        y,
        config.FRAME_HEIGHT - y - height,
        x,
        config.FRAME_WIDTH - x - width,
        cv2.BORDER_CONSTANT,
    )


class FrameClock:
    def __init__(self, cap, live: bool = False):
        self.cap = cap
        self.live = live
        self.period = 1.0 / video_fps(cap)
        self.previous = None
        self.elapsed = 0.0
        self.fallbacks = 0

    def tick(self) -> float:
        stamp = time.perf_counter() if self.live else self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        dt = self.period
        if self.previous is not None:
            if math.isfinite(stamp) and stamp > self.previous:
                dt = stamp - self.previous
            else:
                self.fallbacks += 1
            self.elapsed += dt
        if math.isfinite(stamp) and stamp >= 0 and (self.previous is None or stamp > self.previous):
            self.previous = stamp
        else:
            self.previous = (self.previous or 0.0) + self.period
        return dt


class Monitor:
    def __init__(self, model, is_coco: bool, every_n: int, tracker_name: str, serial=None):
        self.birds = BirdTracker(model, is_coco, every_n, tracker_name)
        self.paths = {}
        self.visible = {}
        self.threat_ids = []
        self.switch = CurtailSwitch()
        self.turbine = Turbine()
        self.serial = serial
        self.target = None
        self.flight = None
        self.curtailing = False
        self.risk = 0.0

    def step(self, frame, dt: float):
        targets = self.birds.update(frame, dt)
        self.paths = {i: path for i, path in self.paths.items() if i in self.birds.tracks}
        self.visible = {}
        self.threat_ids = []
        for bird in targets:
            i = bird["track_id"]
            if i not in self.paths:
                self.paths[i] = FlightPath()
            flight = self.paths[i].update(*bbox_center(bird["bbox"]), dt)
            self.visible[i] = (bird, flight)
            if bird["confirmed"] and is_threat(bird["protected"], flight):
                self.threat_ids.append(i)
        for i, path in self.paths.items():
            if i not in self.visible:
                path.lost(dt)

        # Sidebar tracks one priority bird, while any confirmed threat triggers slowdown.
        self.target = self.flight = None
        if self.visible:
            focus = min(
                self.threat_ids or self.visible,
                key=lambda i: (
                    not self.visible[i][0]["protected"],
                    self.visible[i][1]["ttc"],
                    self.visible[i][1]["distance"],
                    i,
                ),
            )
            self.target, self.flight = self.visible[focus]

        self.curtailing = self.switch.update(bool(self.threat_ids), dt)
        self.risk = risk_score(self.target, self.flight, self.curtailing)
        self.turbine.set_feathered(self.curtailing)
        self.turbine.step(dt)

        if self.serial is not None:
            self.serial.send_pitch(self.turbine.target_pitch)

    def csv_row(self, frame_num: int, time_s: float, process_ms: float) -> list:
        row = [frame_num, round(time_s, 3)]
        if self.target is None:
            row += ["", ""]
        else:
            row += [self.target["name"], round(self.target["conf"], 3)]

        if self.flight is None:
            row += ["", "", "", "", "", ""]
        else:
            f = self.flight
            ttc = "inf" if math.isinf(f["ttc"]) else round(f["ttc"], 2)
            row += [
                round(f["x"], 1), round(f["y"], 1),
                round(f["vx"], 1), round(f["vy"], 1),
                round(f["tortuosity"], 3), ttc,
            ]

        target = self.target or {}
        row += [
            round(self.risk, 2),
            int(self.curtailing),
            round(self.turbine.pitch, 2),
            round(self.turbine.rpm, 2),
            round(process_ms, 2),
            target.get("track_id", ""),
            len(self.visible),
            ";".join(map(str, self.threat_ids)),
            int(target.get("detected", False)),
            int(target.get("confirmed", False)),
        ]
        return row
