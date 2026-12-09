import argparse
import glob
import math
import os
import random
from collections import defaultdict

import cv2
import numpy as np

from altamont import config
from altamont.detection import find_birds, load_model
from altamont.pipeline import resize_frame
from training.false_alarms import match, read_boxes

EAGLE_WINGSPAN_M = 2.0
CAMERA_FOV_DEG = 60.0
SCALES = [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.125]
HAZE = [0.0, 0.3, 0.5, 0.7, 0.85]


def distance_m(side_px: float, frame_width: int = config.FRAME_WIDTH) -> float:
    """How far away a 2 m eagle would be to look this big, on a 1280 px wide camera with a 60 degree lens."""
    focal_px = (frame_width / 2) / math.tan(math.radians(CAMERA_FOV_DEG / 2))
    return EAGLE_WINGSPAN_M * focal_px / max(side_px, 1e-6)


def shrink(frame, box, scale: float):
    """Shrink the whole scene around the bird, as if it were further away, on a canvas the original size."""
    if scale == 1.0:
        return frame, box
    height, width = frame.shape[:2]
    small = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.empty_like(frame)
    canvas[:] = np.median(frame.reshape(-1, 3), axis=0)
    x, y, w, h = box
    cx, cy = (x + w / 2) * scale, (y + h / 2) * scale
    ox, oy = int(width / 2 - cx), int(height / 2 - cy)
    sh, sw = small.shape[:2]
    x1, y1 = max(0, ox), max(0, oy)
    x2, y2 = min(width, ox + sw), min(height, oy + sh)
    canvas[y1:y2, x1:x2] = small[y1 - oy:y2 - oy, x1 - ox:x2 - ox]
    new_box = (int(x * scale + ox), int(y * scale + oy), max(1, int(w * scale)), max(1, int(h * scale)))
    return canvas, new_box


def add_haze(frame, amount: float):
    if amount == 0:
        return frame
    sky = np.full_like(frame, 200)
    return cv2.addWeighted(frame, 1 - amount, sky, amount, 0)


# Realistic long-range camera: what a plain shrink leaves out. Each setting is a typical value, stated so it can be challenged.
LENS_BLUR_SIGMA_PX = 0.8      # optics + sensor softness of a low-cost camera, in pixels
SENSOR_NOISE_DN = 3.0         # read/shot noise, standard deviation in 8-bit levels
JPEG_QUALITY = 75             # typical IP-camera video stream
VISIBILITY_M = 20000          # clear day; contrast falls as exp(-3.912 d / V) (Koschmieder)


def degrade(frame, distance: float, rng):
    """Add lens blur, distance-dependent atmospheric contrast loss, sensor noise and video compression."""
    out = cv2.GaussianBlur(frame, (0, 0), LENS_BLUR_SIGMA_PX).astype(np.float32)
    keep = math.exp(-3.912 * distance / VISIBILITY_M)
    out = keep * out + (1 - keep) * 200.0
    out += rng.normal(0, SENSOR_NOISE_DN, out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, data = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def pick_birds(images: str, min_side: int, per_video: int, limit: int, seed: int) -> list:
    label_dir = images.replace("images", "labels")
    by_video = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(images, "*.jpg"))):
        name = os.path.splitext(os.path.basename(path))[0]
        boxes = read_boxes(os.path.join(label_dir, name + ".txt"), config.FRAME_WIDTH, config.FRAME_HEIGHT)
        if len(boxes) == 1 and math.sqrt(boxes[0][2] * boxes[0][3]) >= min_side:
            by_video[name.rsplit("_", 1)[0]].append((path, boxes[0]))
    rng = random.Random(seed)
    chosen = []
    for items in by_video.values():
        chosen += rng.sample(items, min(per_video, len(items)))
    rng.shuffle(chosen)
    return chosen[:limit]


def video_of(path: str) -> str:
    return os.path.basename(path).rsplit("_", 1)[0]


def bootstrap_by_video(hits, videos, resamples: int = 1000, seed: int = 0):
    """95% interval of the detection rate, resampling whole videos (birds from one video aren't independent)."""
    names = sorted(set(videos))
    index = {v: i for i, v in enumerate(names)}
    found = np.zeros(len(names))
    count = np.zeros(len(names))
    for hit, video in zip(hits, videos):
        found[index[video]] += hit
        count[index[video]] += 1
    picks = np.random.default_rng(seed).integers(0, len(names), size=(resamples, len(names)))
    rates = found[picks].sum(axis=1) / count[picks].sum(axis=1)
    return np.percentile(rates, [2.5, 97.5]), found, count, picks


def range_at(distances, rates, target: float) -> float:
    """Distance where the detection rate first falls to the target, interpolating on log distance."""
    for (d1, r1), (d2, r2) in zip(zip(distances, rates), zip(distances[1:], rates[1:])):
        if r1 >= target > r2:
            t = (r1 - target) / (r1 - r2)
            return math.exp(math.log(d1) + t * (math.log(d2) - math.log(d1)))
    return float("nan") if rates[0] < target else distances[-1]


def main():
    parser = argparse.ArgumentParser(description="Controlled experiment: how bird distance and haze change detection")
    parser.add_argument("images", nargs="?", default=os.path.join("datasets", "fbd_sv", "images", "val"))
    parser.add_argument("--min-side", type=int, default=48, help="only start from birds at least this big")
    parser.add_argument("--per-video", type=int, default=8)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join("experiments", "results", "distance_experiment"))
    args = parser.parse_args()

    birds = pick_birds(args.images, args.min_side, args.per_video, args.limit, args.seed)
    videos = [video_of(path) for path, _ in birds]
    model, is_coco = load_model()
    print(f"{len(birds)} birds from {len(set(videos))} videos (one per frame, at most {args.per_video} per video, each at least {args.min_side} px)")

    conditions = [("clean", "scale", SCALES), ("realistic", "scale", SCALES), ("clean", "haze", HAZE)]
    rows, curves = [], {}
    for condition, variable, levels in conditions:
        rng = np.random.default_rng(args.seed)
        per_level = []
        for level in levels:
            hits, sizes = [], []
            for path, box in birds:
                frame = resize_frame(cv2.imread(path))
                if variable == "scale":
                    frame, test_box = shrink(frame, box, level)
                else:
                    frame, test_box = add_haze(frame, level), box
                side = math.sqrt(test_box[2] * test_box[3])
                if condition == "realistic":
                    frame = degrade(frame, distance_m(side), rng)
                sizes.append(side)
                found, _ = match([test_box], find_birds(model, is_coco, frame), 0.3)
                hits.append(int(found[0]))
            side = float(np.median(sizes))
            rate = float(np.mean(hits))
            (low, high), *_ = bootstrap_by_video(hits, videos)
            rows.append((condition, variable, level, side, distance_m(side), rate, low, high))
            per_level.append(hits)
            print(f"  {condition:9s} {variable} {level:<5}  bird ~{side:5.1f} px  (eagle at ~{distance_m(side):4.0f} m)  "
                  f"found {100 * rate:5.1f}%  [{100 * low:.1f}, {100 * high:.1f}]", flush=True)
        curves[(condition, variable)] = np.array(per_level)

    summary = []
    for condition in ("clean", "realistic"):
        scale_rows = [r for r in rows if r[0] == condition and r[1] == "scale"]
        distances = [r[4] for r in scale_rows]
        hits = curves[(condition, "scale")]
        _, _, _, picks = bootstrap_by_video(hits[0], videos)
        names = sorted(set(videos))
        index = np.array([names.index(v) for v in videos])
        found = np.zeros((len(hits), len(names)))
        count = np.bincount(index, minlength=len(names)).astype(float)
        for level, level_hits in enumerate(hits):
            found[level] = np.bincount(index, weights=level_hits, minlength=len(names))
        for target in (0.6, 0.5):
            point = range_at(distances, [r[5] for r in scale_rows], target)
            spread = [range_at(distances, list(found[:, p].sum(axis=1) / count[p].sum()), target) for p in picks]
            low, high = np.nanpercentile(spread, [2.5, 97.5])
            summary.append((condition, target, point, low, high))
            print(f"  {condition:9s} range where detection falls to {100 * target:.0f}%: {point:.0f} m  [{low:.0f}, {high:.0f}]")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".csv", "w") as f:
        f.write("condition,variable,level,median_bird_px,eagle_distance_m,detection_rate,ci_low,ci_high\n")
        for row in rows:
            f.write("%s,%s,%s,%.1f,%.0f,%.4f,%.4f,%.4f\n" % row)
    with open(args.out + "_range.csv", "w") as f:
        f.write("condition,detection_rate,eagle_range_m,ci_low,ci_high\n")
        for row in summary:
            f.write("%s,%.2f,%.0f,%.0f,%.0f\n" % row)
    print(f"Saved {args.out}.csv and {args.out}_range.csv")
    plot(rows, args.out + ".png")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for condition, color, label in (("clean", "#adb5bd", "clean shrink"), ("realistic", "#d9480f", "with blur, noise, haze, JPEG")):
        r = [x for x in rows if x[0] == condition and x[1] == "scale"]
        d = [x[4] for x in r]
        a.fill_between(d, [100 * x[6] for x in r], [100 * x[7] for x in r], color=color, alpha=0.2, lw=0)
        a.plot(d, [100 * x[5] for x in r], "o-", color=color, label=label)
        if condition == "realistic":
            for x in r:
                a.annotate(f"{x[3]:.0f}px", (x[4], 100 * x[5]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#555")
    a.set_xlabel("Distance of a 2 m eagle (m), 1280 px camera, 60° lens")
    a.set_ylabel("Birds detected (%), 95% interval shaded")
    a.set_title("Detection vs distance")
    a.set_ylim(0, 105)
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
    r = [x for x in rows if x[1] == "haze"]
    h = [100 * x[2] for x in r]
    b.fill_between(h, [100 * x[6] for x in r], [100 * x[7] for x in r], color="#1c7ed6", alpha=0.2, lw=0)
    b.plot(h, [100 * x[5] for x in r], "o-", color="#1c7ed6")
    b.set_xlabel("Haze (% of contrast removed)")
    b.set_title("Detection vs haze (original size)")
    b.set_ylim(0, 105)
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
