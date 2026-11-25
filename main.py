import argparse
import csv
import os
import time
from datetime import datetime

import cv2

from altamont import config
from altamont.dashboard import Dashboard
from altamont.detection import available_trackers, load_model
from altamont.pipeline import CSV_COLUMNS, Monitor, open_video, resize_frame, video_fps
from altamont.turbine import SerialLink

results_dir = os.path.join("experiments", "results")


def get_args():
    parser = argparse.ArgumentParser(description="Raptor detection and turbine curtailment monitor")
    parser.add_argument("source", help="video file, camera number, or 'webcam'")
    parser.add_argument("--model", default=config.MODEL_PATH)
    parser.add_argument("--every", type=int, default=5, help="run YOLO every N frames and track in between")
    parser.add_argument("--tracker", default="MIL", choices=["MIL", "CSRT", "KCF", "MOSSE"])
    parser.add_argument("--serial", help="serial port for the pitch microcontroller")
    parser.add_argument("--log", help="where to save the telemetry CSV")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--headless", action="store_true", help="don't open a window")
    return parser.parse_args()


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

    model, is_coco = load_model(args.model)
    serial = SerialLink(args.serial) if args.serial else None
    monitor = Monitor(model, is_coco, args.every, args.tracker, serial)
    dashboard = None if args.headless else Dashboard()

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
                cv2.imshow("Altamont Pass", dashboard.draw(frame, loop_fps, mode, monitor, dt))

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
