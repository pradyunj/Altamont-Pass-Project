import math

import cv2

from altamont import config
from altamont.detection import BirdTracker, bbox_center
from altamont.kinematics import CurtailSwitch, FlightPath, is_threat
from altamont.risk import assess
from altamont.turbine import Turbine

CSV_COLUMNS = ["frame", "time_s", "object", "conf", "x", "y", "vx", "vy",
               "tortuosity", "ttc_s", "risk", "curtailing", "pitch_deg", "rpm", "process_ms"]


def open_video(source: str):
    if source == "webcam":
        source = "0"
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        print(f"Error opening video {source}. Check the path or camera permissions!")
        return None
    return cap


def video_fps(cap) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps > 0 and not math.isnan(fps):
        return fps
    return config.DEFAULT_FPS


def resize_frame(frame):
    if frame.shape[1] == config.FRAME_WIDTH and frame.shape[0] == config.FRAME_HEIGHT:
        return frame
    return cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))


class Monitor:
    def __init__(self, model, is_coco: bool, every_n: int, tracker_name: str, serial=None):
        self.birds = BirdTracker(model, is_coco, every_n, tracker_name)
        self.path = FlightPath()
        self.switch = CurtailSwitch()
        self.turbine = Turbine()
        self.serial = serial
        self.target = None
        self.flight = None
        self.curtailing = False
        self.assessment = assess(None, None, False, 0.0)

    def step(self, frame, dt: float):
        self.target = self.birds.update(frame)

        threat = False
        if self.target is None:
            self.path.lost(dt)
            self.flight = None
        else:
            cx, cy = bbox_center(self.target["bbox"])
            self.flight = self.path.update(cx, cy, dt)
            confirmed = self.target.get("confirmed", True)
            threat = confirmed and is_threat(self.target["protected"], self.flight)

        self.curtailing = self.switch.update(threat, dt)
        self.assessment = assess(self.target, self.flight, self.curtailing, self.switch.hold_left)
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
            row += [round(f["x"], 1), round(f["y"], 1), round(f["vx"], 1), round(f["vy"], 1), round(f["tortuosity"], 3), ttc]

        row += [round(self.assessment["risk"], 2), int(self.curtailing), round(self.turbine.pitch, 2), round(self.turbine.rpm, 2), round(process_ms, 2)]
        return row
