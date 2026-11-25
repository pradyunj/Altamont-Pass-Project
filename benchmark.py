import argparse
import csv
import os
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from altamont import config
from altamont.detection import available_trackers, load_model
from altamont.pipeline import Monitor, open_video, resize_frame, video_fps
from altamont.turbine import Turbine

results_dir = os.path.join("experiments", "results")


def time_one_setup(model, is_coco, video_path, every_n, tracker_name, max_frames):
    cap = open_video(video_path)
    if cap is None:
        return None

    dt = 1 / video_fps(cap)
    monitor = Monitor(model, is_coco, every_n, tracker_name)
    step_times = []
    frames_with_target = 0

    while len(step_times) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame = resize_frame(frame)

        start = time.perf_counter()
        monitor.step(frame, dt)
        step_times.append((time.perf_counter() - start) * 1000)

        if monitor.target is not None:
            frames_with_target += 1

    cap.release()
    if not step_times:
        return None

    step_times = np.array(step_times)
    return {
        "tracker": tracker_name,
        "every_n": every_n,
        "frames": len(step_times),
        "mean_ms": round(float(step_times.mean()), 2),
        "p95_ms": round(float(np.percentile(step_times, 95)), 2),
        "fps": round(1000 / float(step_times.mean()), 1),
        "target_found_pct": round(100 * frames_with_target / len(step_times), 1),
    }


def speed_test(video_path, model_path, every_values, trackers, max_frames, timestamp):
    cap = open_video(video_path)
    if cap is None:
        return
    cap.release()

    model, is_coco = load_model(model_path)
    warmup = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), np.uint8)
    for _ in range(3):
        model.predict(source=warmup, verbose=False)

    rows = []
    for tracker_name in trackers:
        for every_n in every_values:
            row = time_one_setup(model, is_coco, video_path, every_n, tracker_name, max_frames)
            if row is None:
                print(f"No frames read from {video_path}")
                return
            rows.append(row)
            print(f"{tracker_name:5s} every {every_n:2d}: {row['fps']:6.1f} fps | p95 {row['p95_ms']:6.1f} ms | target found in {row['target_found_pct']}% of frames")

    csv_path = os.path.join(results_dir, f"{timestamp}_speed.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plt.figure(figsize=(7, 4.5))
    for tracker_name in trackers:
        points = [r for r in rows if r["tracker"] == tracker_name]
        plt.plot([r["every_n"] for r in points], [r["fps"] for r in points], "o-", label=tracker_name)
    plt.xlabel("YOLO runs every N frames")
    plt.ylabel("Processing speed (frames/s)")
    plt.title(f"Measured speed on {os.path.basename(video_path)} ({rows[0]['frames']} frames)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    png_path = os.path.join(results_dir, f"{timestamp}_speed.png")
    plt.savefig(png_path, dpi=200)
    plt.close()
    print(f"Saved {csv_path} and {png_path}")


def simulate_brake(delay_s: float, dt: float = 0.02, duration: float = 40.0):
    turbine = Turbine()
    steps = int(duration / dt)
    times = np.arange(steps) * dt
    pitch = np.zeros(steps)
    rpm = np.zeros(steps)

    for i, t in enumerate(times):
        turbine.set_feathered(t >= delay_s)
        turbine.step(dt)
        pitch[i] = turbine.pitch
        rpm[i] = turbine.rpm

    return times, pitch, rpm


def brake_test(timestamp):
    slow_rpm = config.FEATHERED_RPM + 0.1 * (config.NOMINAL_RPM - config.FEATHERED_RPM)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    for delay in [0.1, 0.5, 1.0, 2.0]:
        times, pitch, rpm = simulate_brake(delay)
        ax1.plot(times, pitch, label=f"{delay} s delay")
        ax2.plot(times, rpm, label=f"{delay} s delay")

        slowed = np.nonzero(rpm <= slow_rpm)[0]
        if len(slowed) > 0:
            print(f"delay {delay} s -> rotor down to 10% speed after {times[slowed[0]]:.2f} s")
        else:
            print(f"delay {delay} s -> rotor never got down to 10% speed")

    ax1.set_ylabel("Blade pitch (deg)")
    ax1.set_title("Simulated turbine response (model, not field data)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.set_ylabel("Rotor speed (rpm)")
    ax2.set_xlabel("Time after bird detected (s)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()

    png_path = os.path.join(results_dir, f"{timestamp}_brake_sim.png")
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    print(f"Saved {png_path}")


def main():
    parser = argparse.ArgumentParser(description="Measure pipeline speed and simulate turbine braking")
    parser.add_argument("video", nargs="?", help="video to time the pipeline on (leave out to only run the brake sim)")
    parser.add_argument("--model", default=config.MODEL_PATH)
    parser.add_argument("--every", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--trackers", nargs="+")
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()

    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    brake_test(timestamp)
    if args.video:
        speed_test(args.video, args.model, args.every, args.trackers or available_trackers(), args.frames, timestamp)


if __name__ == "__main__":
    main()
