"""Shared pieces for scoring the system on labelled video frames, with error bars.

Detections are cached per folder and detector size, so trying different motion-check settings or
ignore regions doesn't re-run the AI. Error bars come from resampling whole videos (frames from one
video are not independent), 1,000 times with replacement, and reading off the 2.5th and 97.5th percentiles.
"""
import glob
import json
import os
import pickle
from collections import defaultdict

import cv2
import numpy as np

from altamont import config
from altamont.detection import find_birds, load_model, outside_ignore_regions
from altamont.motion import MotionGate
from altamont.pipeline import resize_frame
from training.false_alarms import SIZE_BINS, match, read_boxes, size_bin

BIN_LABELS = [label for _, _, label in SIZE_BINS]
RESAMPLES = 1000


def video_of(path: str) -> str:
    return os.path.basename(path).rsplit("_", 1)[0]


def videos_in(images: str) -> dict:
    videos = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(images, "*.jpg"))):
        videos[video_of(path)].append(path)
    return dict(videos)


def _cache_path(images: str, tag: str) -> str:
    split = os.path.basename(os.path.normpath(images))
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(images))), "cache")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{split}_{tag}.pkl")


def _fresh(cache: str, *sources: str) -> bool:
    return os.path.exists(cache) and all(os.path.getmtime(cache) > os.path.getmtime(s) for s in sources if os.path.exists(s))


def detect(images: str, imgsz: int = None) -> dict:
    """{video: [(truth_boxes, birds), ...]} for every frame, using the current two-stage models."""
    imgsz = imgsz or config.DETECTOR_SIZE
    cache = _cache_path(images, f"detections_{imgsz}")
    if _fresh(cache, config.DETECTOR_PATH, config.CLASSIFIER_PATH):
        with open(cache, "rb") as f:
            return pickle.load(f)
    config.DETECTOR_SIZE = config.INFERENCE_SIZE = imgsz
    label_dir = images.replace("images", "labels")
    model, is_coco = load_model()
    out, done = {}, 0
    for video, paths in videos_in(images).items():
        frames = []
        for path in paths:
            frame = resize_frame(cv2.imread(path))
            name = os.path.splitext(os.path.basename(path))[0]
            truth = read_boxes(os.path.join(label_dir, name + ".txt"), config.FRAME_WIDTH, config.FRAME_HEIGHT)
            birds = [{"bbox": tuple(int(v) for v in b["bbox"]), "name": b["name"], "conf": b["conf"]} for b in find_birds(model, is_coco, frame)]
            frames.append((truth, birds))
            done += 1
            if done % 500 == 0:
                print(f"  detected {done} frames", flush=True)
        out[video] = frames
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    return out


def motion_shares(images: str, detections: dict, var_threshold: float) -> dict:
    """{video: [[moving share of each detection], ...]}; inf while the background model warms up (everything passes)."""
    cache = _cache_path(images, f"motion_var{var_threshold:g}")
    if _fresh(cache, _cache_path(images, f"detections_{config.DETECTOR_SIZE}")):
        with open(cache, "rb") as f:
            return pickle.load(f)
    out = {}
    for video, paths in videos_in(images).items():
        gate = MotionGate(var_threshold=var_threshold)
        shares = []
        for path, (_, birds) in zip(paths, detections[video]):
            gate.update(resize_frame(cv2.imread(path)))
            warm = gate.frames <= gate.warmup
            shares.append([float("inf") if warm else gate.moving_share(b["bbox"]) for b in birds])
        out[video] = shares
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    return out


def load_ignore_regions(path: str) -> dict:
    if not path:
        return {}
    with open(path) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


STAT_KEYS = [f"found:{b}" for b in BIN_LABELS] + [f"total:{b}" for b in BIN_LABELS] + ["false", "false_eagle", "frames", "empty", "empty_alarm"]


def score(detections: dict, shares: dict = None, min_share: float = None, regions: dict = None, iou: float = 0.3):
    """Per-video counts as a (videos x STAT_KEYS) array, plus the video names."""
    names = sorted(detections)
    table = np.zeros((len(names), len(STAT_KEYS)))
    col = {k: i for i, k in enumerate(STAT_KEYS)}
    for row, video in enumerate(names):
        for n, (truth, birds) in enumerate(detections[video]):
            if shares is not None:
                birds = [b for b, s in zip(birds, shares[video][n]) if s >= min_share]
            if regions:
                birds = outside_ignore_regions(birds, regions.get(video, []))
            hits, extra = match(truth, birds, iou)
            for box, hit in zip(truth, hits):
                table[row, col[f"total:{size_bin(box)}"]] += 1
                table[row, col[f"found:{size_bin(box)}"]] += hit
            table[row, col["false"]] += len(extra)
            table[row, col["false_eagle"]] += sum(b["name"] == "Eagle" for b in extra)
            table[row, col["frames"]] += 1
            if not truth:
                table[row, col["empty"]] += 1
                table[row, col["empty_alarm"]] += bool(extra)
    return table, names


def metrics(sums) -> dict:
    """Headline numbers from column sums (works on one row of sums or a resamples x columns array)."""
    c = {k: sums[..., i] for i, k in enumerate(STAT_KEYS)}
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"recall " + b.split()[0]: 100 * c[f"found:{b}"] / c[f"total:{b}"] for b in BIN_LABELS}
        found = sum(c[f"found:{b}"] for b in BIN_LABELS)
        total = sum(c[f"total:{b}"] for b in BIN_LABELS)
        out["recall all"] = 100 * found / total
        out["false alarms"] = c["false"]
        out["false per frame"] = c["false"] / c["frames"]
        out["false eagle /1000fr"] = 1000 * c["false_eagle"] / c["frames"]
        out["bird-free w/ alarm %"] = 100 * c["empty_alarm"] / c["empty"]
    return out


def bootstrap(table, seed: int = 0, resamples: int = RESAMPLES) -> dict:
    """{metric: (value, low, high)} with a 95% interval from resampling videos."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(table), size=(resamples, len(table)))
    point = metrics(table.sum(axis=0))
    spread = metrics(table[picks].sum(axis=1))
    out = {}
    for k, v in point.items():
        if k == "false alarms":
            # a total, not a rate: its spread across resamples isn't meaningful for comparing systems
            out[k] = (float(v), float("nan"), float("nan"))
            continue
        low, high = np.nanpercentile(spread[k], [2.5, 97.5])
        out[k] = (float(v), float(low), float(high))
    return out


def paired_difference(table_a, table_b, key: str, seed: int = 0, resamples: int = RESAMPLES):
    """B minus A for one metric, resampling the same videos for both, so shared difficulty cancels out."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(table_a), size=(resamples, len(table_a)))
    diff = metrics(table_b[picks].sum(axis=1))[key] - metrics(table_a[picks].sum(axis=1))[key]
    point = metrics(table_b.sum(axis=0))[key] - metrics(table_a.sum(axis=0))[key]
    low, high = np.nanpercentile(diff, [2.5, 97.5])
    return float(point), float(low), float(high)


def fmt(value, low, high, digits=1, suffix="") -> str:
    if np.isnan(low):
        return f"{value:.{digits}f}{suffix}"
    return f"{value:.{digits}f}{suffix} [{low:.{digits}f}, {high:.{digits}f}]"
