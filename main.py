import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2

from altamont import config
from altamont.dashboard import Dashboard
from altamont.detection import available_trackers, load_model
from altamont.pipeline import CSV_COLUMNS, Monitor, open_video, resize_frame, video_fps
from altamont.turbine import SerialLink

results_dir = os.path.join("experiments", "results")
WINDOW_NAME = "Altamont Pass"


def get_args():
    parser = argparse.ArgumentParser(description="Raptor detection and turbine curtailment monitor")
    parser.add_argument("source", help="video file, camera number, or 'webcam'")
    parser.add_argument("--model", help="a single YOLO model (default: the two-stage detector and classifier if trained)")
    parser.add_argument("--every", type=int, default=5, help="run YOLO every N frames and track in between")
    parser.add_argument("--tracker", default="MIL", choices=["MIL", "CSRT", "KCF", "MOSSE"])
    parser.add_argument("--serial", help="serial port for the pitch microcontroller")
    parser.add_argument("--log", help="where to save the telemetry CSV")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--headless", action="store_true", help="don't open a window")
    parser.add_argument("--turbine", type=int, nargs=3, metavar=("X", "Y", "RADIUS"), help="hub position and blade length in pixels")
    parser.add_argument("--pick-turbine", action="store_true", help="click the hub, then a blade tip, on the first frame")
    parser.add_argument("--ui-scale", type=int, default=2 if sys.platform == "darwin" else 1, help="2 for sharp text on Retina/HiDPI screens")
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


def process_video(args) -> None:
    if args.tracker not in available_trackers():
        print(f"{args.tracker} isn't in this OpenCV build. Options: {', '.join(available_trackers())}")
        return

    cap = open_video(args.source)
    if cap is None:
        return

    is_live = args.source == "webcam" or args.source.isdigit()
    fps = video_fps(cap)
    dt = 1 / fps

    calibrated = set_turbine(args, cap)
    model, is_coco = load_model(args.model)
    serial = SerialLink(args.serial) if args.serial else None
    monitor = Monitor(model, is_coco, args.every, args.tracker, serial)
    dashboard = None
    if not args.headless:
        dashboard = Dashboard(calibrated, args.ui_scale)
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW_NAME, dashboard.width, config.FRAME_HEIGHT)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = args.log or os.path.join(results_dir, f"{timestamp}_telemetry.csv")
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(CSV_COLUMNS)

    mode = f"YOLO/{args.every} + {args.tracker}"
    frame_num = 0
    loop_fps = 0.0
    start_time = time.perf_counter()
    next_frame_time = start_time

    try:
        while True:
            loop_start = time.perf_counter()

            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            frame = resize_frame(frame)

            step_start = time.perf_counter()
            monitor.step(frame, dt)
            process_ms = (time.perf_counter() - step_start) * 1000

            time_s = time.perf_counter() - start_time if is_live else frame_num * dt
            csv_writer.writerow(monitor.csv_row(frame_num, time_s, process_ms))

            if dashboard is not None:
                cv2.imshow(WINDOW_NAME, dashboard.draw(frame, loop_fps, mode, monitor, dt))

                next_frame_time += dt
                wait_ms = 1 if is_live else max(1, int((next_frame_time - time.perf_counter()) * 1000))
                if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                    break

            loop_time = time.perf_counter() - loop_start
            current_fps = 1 / loop_time if loop_time > 0 else 0
            loop_fps = current_fps if frame_num == 1 else 0.9 * loop_fps + 0.1 * current_fps

            if args.max_frames and frame_num >= args.max_frames:
                break

    except Exception as e:
        print(f"Error in process_video: {e}")

    finally:
        cap.release()
        csv_file.close()
        if serial is not None:
            serial.close()
        if dashboard is not None:
            cv2.destroyAllWindows()

    print(f"{frame_num} frames, {monitor.switch.events} curtail events. Telemetry saved to {csv_path}")


def main():
    process_video(get_args())


if __name__ == "__main__":
    main()
