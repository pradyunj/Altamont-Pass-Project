import argparse
import csv
import os
import sys
import math
from contextlib import ExitStack
from types import SimpleNamespace
import time
from datetime import datetime

import cv2
import numpy as np

import config
from frontend import Dashboard
from model import Stabilizer, available_trackers, load_model
from backend import (
    CSV_COLUMNS,
    CurtailSwitch,
    FlightPath,
    FrameClock,
    Monitor,
    SerialLink,
    Turbine,
    is_threat,
    open_video,
    resize_frame,
)

results_dir = "output"
WINDOW_NAME = "Altamont Pass"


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

    def on_click(event, x, y, flags, param):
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
    return hx, hy, int(((tx - hx) ** 2 + (ty - hy) ** 2) ** 0.5)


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


def display(ui, image, wait):
    cv2.imshow(WINDOW_NAME, image)
    key = cv2.waitKey(wait) & 255
    if key == 32:
        paused = image.copy()
        cv2.rectangle(paused, (18, 10), (360, 80), (12, 8, 3), -1)
        cv2.putText(paused, "Paused   /   Space to resume", (35, 53),
                    cv2.FONT_HERSHEY_SIMPLEX, .66, (93, 187, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, paused)
        while True:
            key = cv2.waitKey(50) & 255
            if key in (27, ord("q"), 32) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    ui.key(key)
    return key not in (27, ord("q")) and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1


def process_video(args) -> None:
    if args.tracker not in available_trackers():
        print(f"{args.tracker} isn't in this OpenCV build. Options: {', '.join(available_trackers())}")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    csv_path = args.log or os.path.join(results_dir, f"{timestamp}_telemetry.csv")
    conflict = f"Log already exists. Choose a new --log path. Kept {csv_path}"
    if os.path.lexists(csv_path):
        raise SystemExit(conflict)

    with ExitStack() as resources:
        cap = open_video(args.source)
        if cap is None:
            return

        resources.callback(cap.release)
        is_live = args.source == "webcam" or args.source.isdigit()
        clock = FrameClock(cap, is_live)

        calibrated = set_turbine(args, cap)
        model, is_coco = load_model(args.model)
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        # Keep the exclusive create even after the early check. Another run
        # may have claimed this name while we were loading the detector.
        try:
            csv_file = resources.enter_context(open(csv_path, "x", newline=""))
        except FileExistsError:
            raise SystemExit(conflict) from None
        serial = SerialLink(args.serial) if args.serial else None
        if serial is not None:
            resources.callback(serial.close)
        monitor = Monitor(model, is_coco, args.every, args.tracker, serial)
        monitor.birds.tiles = args.tiles
        align = Stabilizer() if args.stabilize else None
        dashboard = None
        if not args.headless:
            dashboard = Dashboard(calibrated, args.ui_scale, live=is_live)
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            resources.callback(cv2.destroyAllWindows)
            cv2.resizeWindow(WINDOW_NAME, dashboard.width, dashboard.height)

        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(CSV_COLUMNS)

        mode = f"YOLO/{args.every} + {args.tracker}"
        frame_num = 0
        loop_fps = 0.0
        start_time = time.perf_counter()
        next_frame_time = start_time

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
            process_ms = (time.perf_counter() - step_start) * 1000

            time_s = clock.elapsed
            csv_writer.writerow(monitor.csv_row(frame_num, time_s, process_ms))

            if dashboard is not None:
                image = dashboard.draw(frame, loop_fps, mode, monitor, dt)
                next_frame_time += dt
                wait_ms = 1 if is_live else max(1, int((next_frame_time - time.perf_counter()) * 1000))
                if not display(dashboard, image, wait_ms):
                    break
                next_frame_time = max(next_frame_time, time.perf_counter() - dt)

            loop_time = time.perf_counter() - loop_start
            current_fps = 1 / loop_time if loop_time > 0 else 0
            loop_fps = current_fps if frame_num == 1 else 0.9 * loop_fps + 0.1 * current_fps

            if args.max_frames and frame_num >= args.max_frames:
                break

    print(f"{frame_num} frames, {monitor.switch.events} curtail events. Telemetry saved to {csv_path}")


def demo_frames(scale=1):
    """Feed synthetic observations through the same path and rotor simulation."""
    ui = Dashboard(scale=scale)
    ui.layer = 1
    frame = np.zeros((720, 1280, 3), np.uint8)
    scene = SimpleNamespace(visible={}, paths={n: FlightPath() for n in (1, 2, 3)},
                            turbine=Turbine(), switch=CurtailSwitch())
    dt = 1 / 30
    i = 0
    while True:
        u = i / 360 + .22
        coords = [(542 + 436*math.sin(u-1.88), 300+105*math.cos(3*u)),
                  (600+385*math.sin(1.6*u), 210+90*math.sin(4*u)),
                  (405+145*math.cos(5*u), 500+119*math.sin(5*u))]
        for n, (x, y) in enumerate(coords, 1):
            bird = dict(confirmed=True, name="Raptor" if n == 1 else "Bird", conf=1)
            scene.visible[n] = bird, scene.paths[n].update(x, y, dt)
        scene.target, scene.flight = scene.visible[1]
        scene.threat_ids = [1] if is_threat(True, scene.flight) else []
        scene.curtailing = scene.switch.update(bool(scene.threat_ids), dt)
        scene.turbine.set_feathered(scene.curtailing)
        scene.turbine.step(dt)
        if i < 360:
            ui.observe(scene.visible, dt)
            ui.history.append(scene.turbine.rpm)
        else:
            yield ui, ui.draw(frame, 30, "DEMO  /  Synthetic tracks", scene, dt)
        i += 1


def demo(args):
    if args.headless:
        _, image = next(demo_frames(args.ui_scale))
        os.makedirs(results_dir, exist_ok=True)
        path = os.path.join(results_dir, "demo.png")
        if not cv2.imwrite(path, image):
            raise OSError(path)
        print(f"Saved {path}")
        return
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW_NAME, Dashboard.width, Dashboard.height)
    for ui, image in demo_frames(args.ui_scale):
        if not display(ui, image, 33):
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
