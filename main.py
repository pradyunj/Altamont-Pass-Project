import argparse
import csv
import math
import os
import sys
import time
from collections import deque
from datetime import datetime
from types import SimpleNamespace

import cv2
import numpy as np

import config
from model import BirdTracker, Stabilizer, analysis_rect, available_trackers, bbox_center, load_model

RESULTS_DIR = "output"
WINDOW_NAME = "Altamont Pass"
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
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.period = 1.0 / (fps if fps > 0 and not math.isnan(fps) else config.DEFAULT_FPS)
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


def get_args():
    parser = argparse.ArgumentParser(description="Altamont Pass bird tracker")
    parser.add_argument("source", nargs="?", default="demo", help="video file, camera index, 'webcam', or 'demo'")
    parser.add_argument("--model", help="path to a single YOLO model")
    parser.add_argument("--every", type=int, default=5, help="run detector every N frames")
    parser.add_argument("--tracker", default="MIL", choices=["MIL", "CSRT", "KCF", "MOSSE"])
    parser.add_argument("--serial", help="serial port for hardware controller")
    parser.add_argument("--log", help="new telemetry CSV path (existing files are kept)")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--headless", action="store_true", help="run without opening a window")
    parser.add_argument("--turbine", type=int, nargs=3, metavar=("X", "Y", "RADIUS"), help="hub x, y and blade radius")
    parser.add_argument("--pick-turbine", action="store_true", help="click hub and blade tip on first frame")
    parser.add_argument("--ui-scale", type=int, default=2 if sys.platform == "darwin" else 1, help="2 for retina displays")
    parser.add_argument("--tiles", action="store_true", help="run tiled detection on large frames")
    parser.add_argument("--stabilize", action="store_true", help="stabilize camera shake")
    return parser.parse_args()


def pick_turbine(frame):
    clicks = []

    def on_click(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x, y))

    window = "Click the hub, then a blade tip (Esc to skip)"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_click)
    while len(clicks) < 2:
        shown = frame.copy()
        for point in clicks:
            cv2.circle(shown, point, 6, (0, 0, 255), -1)
        cv2.imshow(window, shown)
        if cv2.waitKey(20) & 0xFF == 27:
            break
    cv2.destroyWindow(window)

    if len(clicks) < 2:
        return None
    (hx, hy), (tx, ty) = clicks
    return hx, hy, int(math.hypot(tx - hx, ty - hy))


def set_turbine(args, cap) -> bool:
    turbine = args.turbine
    if args.pick_turbine:
        ret, frame = cap.read()
        if ret:
            turbine = pick_turbine(resize_frame(frame))
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if turbine is None:
        return False
    config.TURBINE_CENTER = (turbine[0], turbine[1])
    config.ROTOR_RADIUS_PX = max(10, turbine[2])
    print(f"Turbine hub at {config.TURBINE_CENTER}, blade length {config.ROTOR_RADIUS_PX} px")
    return True


def display(image, wait: int) -> bool:
    cv2.imshow(WINDOW_NAME, image)
    key = cv2.waitKey(wait) & 0xFF
    if key == 32:
        paused = image.copy()
        cv2.putText(paused, "Paused (Space to resume)", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.imshow(WINDOW_NAME, paused)
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (27, ord("q"), 32) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    return key not in (27, ord("q")) and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1


def draw_overlay(frame, monitor, fps: float):
    out = frame.copy()
    color = (0, 0, 255) if monitor.threat_ids else ((0, 180, 255) if monitor.curtailing else (160, 200, 160))
    cv2.circle(out, config.TURBINE_CENTER, config.ROTOR_RADIUS_PX, color, 2)
    for tid, (bird, _) in monitor.visible.items():
        if "bbox" not in bird:
            continue
        x, y, w, h = bird["bbox"]
        box_col = (0, 180, 255) if bird is monitor.target else (220, 220, 220)
        cv2.rectangle(out, (x, y), (x + w, y + h), box_col, 2)
        cv2.putText(out, f"#{tid} {bird['name']}", (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_col, 1)
    cv2.putText(
        out,
        f"{fps:.0f} FPS | RPM {monitor.turbine.rpm:.1f} | Pitch {monitor.turbine.pitch:.1f} deg",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
    )
    return out


def process_video(args) -> None:
    if args.tracker not in available_trackers():
        print(f"{args.tracker} isn't in this OpenCV build. Options: {', '.join(available_trackers())}")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    csv_path = args.log or os.path.join(RESULTS_DIR, f"{timestamp}_telemetry.csv")
    conflict = f"Log already exists. Choose a new --log path. Kept {csv_path}"
    if os.path.lexists(csv_path):
        raise SystemExit(conflict)

    cap = open_video(args.source)
    if cap is None:
        return

    csv_file = None
    serial = None
    window_open = False
    frame_num = 0
    monitor = None
    try:
        is_live = args.source == "webcam" or args.source.isdigit()
        clock = FrameClock(cap, is_live)
        calibrated = set_turbine(args, cap)
        model, is_coco = load_model(args.model)

        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        # Exclusive create guards against another process claiming csv_path during model load.
        try:
            csv_file = open(csv_path, "x", newline="")
        except FileExistsError:
            raise SystemExit(conflict) from None

        serial = SerialLink(args.serial) if args.serial else None
        monitor = Monitor(model, is_coco, args.every, args.tracker, serial)
        monitor.birds.tiles = args.tiles
        align = Stabilizer() if args.stabilize else None
        if not args.headless:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            window_open = True
            cv2.resizeWindow(WINDOW_NAME, config.FRAME_WIDTH, config.FRAME_HEIGHT)

        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(CSV_COLUMNS)

        loop_fps = 0.0
        next_frame_time = time.perf_counter()

        while True:
            loop_start = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            dt = clock.tick()
            frame_num += 1
            step_start = time.perf_counter()
            if align:
                frame = align.apply(frame)
            monitor.birds.source = frame
            frame = resize_frame(frame)
            monitor.step(frame, dt)
            process_ms = (time.perf_counter() - step_start) * 1000.0
            csv_writer.writerow(monitor.csv_row(frame_num, clock.elapsed, process_ms))

            if not args.headless:
                image = draw_overlay(frame, monitor, loop_fps)
                next_frame_time += dt
                wait_ms = 1 if is_live else max(1, int((next_frame_time - time.perf_counter()) * 1000.0))
                if not display(image, wait_ms):
                    break
                next_frame_time = max(next_frame_time, time.perf_counter() - dt)

            loop_time = time.perf_counter() - loop_start
            current_fps = 1.0 / loop_time if loop_time > 0 else 0.0
            loop_fps = current_fps if frame_num == 1 else 0.9 * loop_fps + 0.1 * current_fps

            if args.max_frames and frame_num >= args.max_frames:
                break
    finally:
        if window_open:
            cv2.destroyAllWindows()
        if serial is not None:
            serial.close()
        if csv_file is not None:
            csv_file.close()
        cap.release()

    events = monitor.switch.events if monitor else 0
    print(f"{frame_num} frames, {events} curtail events. Telemetry saved to {csv_path}")


def demo_frames():
    frame = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), np.uint8)
    scene = SimpleNamespace(
        visible={},
        paths={n: FlightPath() for n in (1, 2, 3)},
        turbine=Turbine(),
        switch=CurtailSwitch(),
    )
    dt = 1.0 / 30.0
    i = 0
    while True:
        u = i / 360.0 + 0.22
        coords = [
            (542 + 436 * math.sin(u - 1.88), 300 + 105 * math.cos(3 * u)),
            (600 + 385 * math.sin(1.6 * u), 210 + 90 * math.sin(4 * u)),
            (405 + 145 * math.cos(5 * u), 500 + 119 * math.sin(5 * u)),
        ]
        for n, (x, y) in enumerate(coords, 1):
            cx, cy = int(x), int(y)
            bird = {"confirmed": True, "name": "Raptor" if n == 1 else "Bird", "conf": 1.0, "bbox": (cx - 12, cy - 12, 24, 24)}
            scene.visible[n] = (bird, scene.paths[n].update(x, y, dt))
        scene.target, scene.flight = scene.visible[1]
        scene.threat_ids = [1] if is_threat(True, scene.flight) else []
        scene.curtailing = scene.switch.update(bool(scene.threat_ids), dt)
        scene.turbine.set_feathered(scene.curtailing)
        scene.turbine.step(dt)
        if i >= 360:
            yield draw_overlay(frame, scene, 30.0)
        i += 1


def demo(args):
    if args.headless:
        image = next(demo_frames())
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "demo.png")
        if not cv2.imwrite(path, image):
            raise OSError(path)
        print(f"Saved {path}")
        return
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW_NAME, config.FRAME_WIDTH, config.FRAME_HEIGHT)
    for image in demo_frames():
        if not display(image, 33):
            break
    cv2.destroyAllWindows()


def main():
    args = get_args()
    if args.source == "demo":
        demo(args)
    else:
        process_video(args)


if __name__ == "__main__":
    main()
