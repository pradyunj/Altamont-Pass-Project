"""Offline video replay, trajectory uncertainty, and warning evaluation."""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import config
import model
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import main
from main import CurtailSwitch, Turbine, compute_tortuosity, resize_frame, risk_score, time_to_collision
from model import analysis_rect, find_birds, motion_roi_birds, motion_windows, suppress_overlapping, tiled_birds

PACED_MODES = ("hybrid", "overlap", "fast-start", "weak", "both-stages")
MOTION_MODES = ("linear5", "linear3", "decay", "auto")
ASSOCIATION_MODES = ("base", "hybrid", "overlap")


def _load_detector(weights: Path, *, single_only: bool = False):
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        raise ValueError("Expected a local .pt weights file")
    import torch
    detector, coco = model.load_model(str(weights.resolve()))
    is_single = not coco and detector.names == {0: "bird"}
    if single_only and not is_single:
        raise ValueError("Expected a single-class bird detector")
    if not single_only and not coco and not is_single:
        raise ValueError("Expected a COCO or single-class bird detector")
    detector.add_callback("on_predict_start", lambda _: torch.set_num_threads(3))
    return detector, coco


def _linear_fit(times, points):
    centered = times - times.mean()
    velocity = centered @ points / (centered @ centered)
    return points.mean(axis=0) - times.mean() * velocity, velocity


def paced_replay(cap, count: int, fps: float, policy: str, process, *, clock=time.perf_counter, wait=time.sleep):
    if type(count) is not int or count <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive frame count and FPS")
    if policy not in ("fifo", "alternate", "latest"):
        raise ValueError(f"Unknown replay policy: {policy}")

    outputs, lag_ms = {}, {}
    start = clock()
    for index in range(count):
        due = start + index / fps
        while clock() < due:
            wait(max(0.0, due - clock()))
        if not cap.grab():
            raise ValueError(f"Video ended at offset {index}")
        if (policy == "alternate" and index % 2) or (
            policy == "latest" and index + 1 < count and clock() >= start + (index + 1) / fps
        ):
            continue
        ok, image = cap.retrieve()
        if not ok or image is None:
            raise ValueError(f"Cannot decode offset {index}")
        outputs[index] = process(image, index)
        lag_ms[index] = (clock() - due) * 1000.0
    return outputs, lag_ms


def paced_tracker(association: str, **options):
    if association not in PACED_MODES:
        raise ValueError(f"Unknown association mode: {association}")
    if association in ("fast-start", "both-stages"):
        options["start_radius"] = 100
    if association in ("weak", "both-stages"):
        options["weak_floor"] = .05
    mode = "overlap" if association == "overlap" else "hybrid"
    return ReplayAssociation(mode, **options)


def paced_video(video: Path, weights: Path, *, policy: str = "latest", size: int = 832,
                frames: int = 125, association: str = "hybrid", motion="linear5",
                horizon=5, confirm_two=False, early=False) -> dict:
    if not video.is_file() or video.suffix.lower() not in (".mp4", ".mov", ".avi"):
        raise ValueError("Expected a local MP4, MOV, or AVI file")
    if type(frames) is not int or frames < 1 or size not in (320, 512, 640, 832):
        raise ValueError("Expected a positive frame limit and supported detector size")

    tracker = paced_tracker(association, motion=motion, horizon=horizon, confirm_two=confirm_two, early=early)
    detector, _ = _load_detector(weights, single_only=True)
    threshold = tracker.weak_floor or config.DETECTOR_CONFIDENCE

    def process(image, index):
        birds = model.find_birds(detector, False, image, pilot_size=size, pilot_confidence=threshold)
        return tracker.update(model.suppress_overlapping(birds), index, fps)

    cap = cv2.VideoCapture(str(video.resolve()))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = min(frames, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        ok, first = cap.read()
        if not ok or count < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read video or determine its frame rate")
        model.find_birds(detector, False, first, pilot_size=size, pilot_confidence=threshold)
        cap.release()
        cap = cv2.VideoCapture(str(video.resolve()))
        outputs, lag = paced_replay(cap, count, fps, policy, process)
    finally:
        cap.release()

    timeline = []
    for index, birds in outputs.items():
        tracks = []
        for bird in birds:
            item = {"id": bird["track_id"], "xywh": [int(v) for v in bird["bbox"]], "confidence": bird["conf"]}
            if "forecast" in bird:
                item["forecast_xy"] = bird["forecast"].tolist()
                item["observations"] = bird["observations"]
                item["remaining_ms"] = 1000.0 * horizon / fps - lag[index]
            tracks.append(item)
        timeline.append({"frame": index, "lag_ms": lag[index], "tracks": tracks})

    return {
        "fps": fps, "width": first.shape[1], "height": first.shape[0],
        "frames": count, "processed": len(outputs), "policy": policy,
        "size": size, "forecast_frames": horizon, "confidence": threshold,
        "motion": motion, "confirm_two": confirm_two, "early": early,
        "association": association, "new_track_confidence": config.DETECTOR_CONFIDENCE,
        "start_radius_px": tracker.start_radius,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "timeline": timeline,
    }


def schedule_frames(cost_ms: dict, fps: float, policy: str = "fifo") -> dict:
    if not math.isfinite(fps) or fps <= 0 or policy not in ("fifo", "drop", "latest", "alternate"):
        raise ValueError("Expected a positive FPS and valid queue policy")
    frames = sorted(cost_ms)
    if any(not isinstance(i, int) or i < 0 or not math.isfinite(cost_ms[i]) or cost_ms[i] < 0 for i in frames):
        raise ValueError("Expected nonnegative frame indices and finite costs")

    result, ready, pos = {}, 0.0, 0
    while pos < len(frames):
        if policy == "latest":
            while pos + 1 < len(frames) and 1000.0 * frames[pos + 1] / fps <= ready:
                pos += 1
        index = frames[pos]
        pos += 1
        release = 1000.0 * index / fps
        if (policy == "drop" and release < ready) or (policy == "alternate" and (index - frames[0]) % 2):
            continue
        ready = max(ready, release) + cost_ms[index]
        result[index] = ready - release
    return result


def _meets_lead(seconds: float, minimum: float) -> bool:
    return seconds > 0 and (seconds >= minimum or math.isclose(seconds, minimum, rel_tol=0.0, abs_tol=1e-9))


def quiet_metrics(seconds, starts, active_seconds):
    """Time-weighted warning burden; zero-event bound assumes a constant Poisson rate."""
    hours = seconds / 3600
    return {
        "false_warning_seconds": active_seconds,
        "false_warning_fraction": active_seconds / seconds if seconds else None,
        "false_starts_per_hour": starts / hours if hours else None,
        "zero_start_poisson_upper_95_per_hour": -math.log(0.05) / hours if hours and not starts else None,
    }


def score(rows, entry: float = None, track: int = None) -> dict:
    if entry is None and track is not None:
        raise ValueError("Quiet clips cannot specify an entry track")
    if entry is not None and (not math.isfinite(entry) or entry <= 0):
        raise ValueError("Entry must be a positive timestamp")
    if track is not None and track < 1:
        raise ValueError("Track IDs start at 1")

    last = first = timed = delivered = immediate = None
    active = other = False
    active_seconds = 0.0
    starts, ready = 0, 0.0

    for number, row in enumerate(rows, 1):
        t = float(row["time_s"])
        if int(row["frame"]) != number or not math.isfinite(t):
            raise ValueError("Expected consecutive frames and finite timestamps")
        if (last is None and t != 0) or (last is not None and t <= last):
            raise ValueError("Video time must start at zero and strictly increase")
        # Hold each warning state until the next sample, never beyond the log.
        if active:
            active_seconds += t - last
        last = t

        has_time = "process_ms" in row
        if timed is not None and timed != has_time:
            raise ValueError("Inconsistent process_ms column")
        timed = has_time
        if timed:
            cost = float(row["process_ms"])
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Invalid process_ms")
            ready = max(t, ready) + cost / 1000.0

        if row["curtailing"] not in ("0", "1"):
            raise ValueError("Expected binary curtailing column")
        on = row["curtailing"] == "1"
        starts += int(on and not active)
        active = on
        ids = {int(i) for i in row["threat_ids"].split(";") if i}
        if ids and not on:
            raise ValueError("Threat IDs present while curtailing is off")
        if entry is not None and t < entry and _meets_lead(config.TTC_CRITICAL_S, entry - t):
            if first is None and track in ids:
                first, delivered = t, (ready if timed else None)
                if timed:
                    immediate = t + cost / 1000.0
            other |= bool(ids - {track})

    if not last or (entry is not None and entry > last):
        raise ValueError("Telemetry does not cover the scored interval")
    if entry is None:
        metrics = quiet_metrics(last, starts, active_seconds)
        return dict(metrics, quiet_seconds=last, false_starts=starts,
                    starts_per_hour=metrics["false_starts_per_hour"])
    return {
        "missed": first is None,
        "lead_seconds": 0 if first is None else entry - first,
        "no_queue_lead_s": max(0.0, entry - immediate) if immediate is not None else (0.0 if timed else None),
        "serial_lead_s": max(0.0, entry - delivered) if delivered is not None else (0.0 if timed else None),
        "other_track_warned": other,
        "available_history_seconds": min(entry, config.TTC_CRITICAL_S),
    }


def review_batch(manifest: Path, required_lead: float) -> dict:
    if not math.isfinite(required_lead) or not 0 < required_lead <= config.TTC_CRITICAL_S:
        raise ValueError("required_lead must fall within (0, TTC_CRITICAL_S]")
    seen, hashes, groups = set(), set(), {}

    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            clip, group = row["clip"].strip(), row["site_day"].strip()
            if not clip or not group or clip in seen:
                raise ValueError("Expected unique clip IDs and site_day groups")
            seen.add(clip)
            data = (manifest.parent / row["log"]).read_bytes()
            digest = hashlib.sha256(data).digest()
            if digest in hashes:
                raise ValueError("Duplicate telemetry file in manifest")
            hashes.add(digest)

            entries = list(csv.DictReader(data.decode("utf-8").splitlines()))
            end = float(row["end_s"])
            if not entries or not math.isfinite(end) or abs(float(entries[-1]["time_s"]) - end) > 0.001:
                raise ValueError("Telemetry end time does not match manifest")

            totals = groups.setdefault(group, {
                "quiet_seconds": 0.0, "false_warning_seconds": 0.0, "false_starts": 0, "encounters": 0,
                "misses": 0, "late": 0, "leads": [], "serial": [],
            })
            if row["kind"] == "quiet":
                if row["entry_s"] or row["track_id"]:
                    raise ValueError("Quiet clips cannot specify entry_s or track_id")
                res = score(entries)
                totals["quiet_seconds"] += res["quiet_seconds"]
                totals["false_starts"] += res["false_starts"]
                totals["false_warning_seconds"] += res["false_warning_seconds"]
            elif row["kind"] == "entry":
                entry = float(row["entry_s"])
                if entry < config.TTC_CRITICAL_S:
                    raise ValueError("Entry clip needs at least TTC_CRITICAL_S of prior video")
                res = score(entries, entry, int(row["track_id"]) if row["track_id"] else None)
                totals["encounters"] += 1
                if res["serial_lead_s"] is not None:
                    # Compare identical encounters even when other logs have no timing.
                    totals["serial"].append(tuple(_meets_lead(res[k], required_lead)
                                                  for k in ("lead_seconds", "no_queue_lead_s", "serial_lead_s")))
                if res["missed"]:
                    totals["misses"] += 1
                else:
                    totals["leads"].append(res["lead_seconds"])
                    totals["late"] += int(not _meets_lead(res["lead_seconds"], required_lead))
            else:
                raise ValueError(f"Unknown clip kind: {row['kind']}")

    if not groups:
        raise ValueError("Empty review manifest")

    def summarize(values):
        quiet = sum(v["quiet_seconds"] for v in values)
        starts = sum(v["false_starts"] for v in values)
        entries = sum(v["encounters"] for v in values)
        misses = sum(v["misses"] for v in values)
        late = sum(v["late"] for v in values)
        leads = [x for v in values for x in v["leads"]]
        serial = [x for v in values for x in v["serial"]]
        on_time = entries - misses - late
        source, immediate, delivered = (map(sum, zip(*serial)) if serial else (0, 0, 0))
        return {
            "serial_timed_encounters": len(serial),
            "serial_on_time": delivered if entries and len(serial) == entries else None,
            "timed_deadlines": dict(source_on_time=source, lost_to_processing=source - immediate,
                                    lost_to_queue=immediate - delivered, delivered_on_time=delivered)
                               if serial else None,
            "quiet_hours": quiet / 3600.0, "false_starts": starts,
            **quiet_metrics(quiet, starts, sum(v["false_warning_seconds"] for v in values)),
            "encounters": entries, "misses": misses, "late": late, "on_time": on_time,
            "on_time_fraction": on_time / entries if entries else None,
            "median_detected_lead_s": median(leads) if leads else None,
        }

    return {
        "required_lead_s": required_lead, "clips": len(seen),
        "pooled": summarize(list(groups.values())),
        "site_days": {g: summarize([v]) for g, v in groups.items()},
    }


def projected_hits(paths, center, radius: float):
    points, hub = np.asarray(paths, dtype=float), np.asarray(center, dtype=float)
    if (
        points.ndim != 3 or points.shape[1] < 2 or points.shape[2] != 2
        or hub.shape != (2,) or not np.isfinite(points).all()
        or not np.isfinite(hub).all() or not math.isfinite(radius) or radius <= 0
    ):
        raise ValueError("Expected finite (N, T, 2) paths, 2D center, and positive radius")
    start = points[:, :-1] - hub
    step = np.diff(points, axis=1)
    squared = (step * step).sum(axis=2)
    fraction = np.divide(-(start * step).sum(axis=2), squared, out=np.zeros_like(squared), where=squared > 0)
    closest = start + np.clip(fraction, 0.0, 1.0)[:, :, None] * step
    return ((closest * closest).sum(axis=2) <= radius ** 2).any(axis=1)


def first_projected_entry(path, center, radius: float) -> float:
    points, hub = np.asarray(path, dtype=float), np.asarray(center, dtype=float)
    if not projected_hits(points[None], hub, radius)[0]:
        return math.inf
    offsets = points - hub
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        c = start @ start - radius * radius
        if c <= 0:
            return float(i)
        step = end - start
        a, b = step @ step, start @ step
        if a == 0 or b >= 0:
            continue
        nearest = start + min(1.0, -b / a) * step
        if nearest @ nearest <= radius * radius:
            return i + min(1.0, float(c / (-b + math.sqrt(max(0.0, b * b - a * c)))))
    return math.inf


def forecast_window(history, fps: float):
    if len(history) != 5 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected five observations and positive FPS")
    times = np.asarray([t for t, _ in history], dtype=float)
    points = np.asarray([p for _, p in history], dtype=float)
    if (
        times.shape != (5,) or points.shape != (5, 2)
        or not np.isfinite(points).all() or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Expected finite 2D centers at strictly increasing timestamps")
    times = times - times[-1]
    fit, velocity = _linear_fit(times, points)
    path = fit + np.arange(6)[:, None] / fps * velocity
    rms_sq = np.mean(((points - (fit + times[:, None] * velocity)) ** 2).sum(axis=1))
    travel = np.linalg.norm(path[-1] - path[0])
    return path, math.sqrt(16.0 + rms_sq + (0.25 * travel) ** 2)


class ResidualPaths:
    def __init__(self, calibration: dict, *, held_out, coverage: float = 0.90):
        if not calibration or held_out in calibration or not 0 < coverage < 1:
            raise ValueError("Expected disjoint calibration groups and coverage in (0, 1)")
        chunks = [np.asarray(v, dtype=float) for v in calibration.values()]
        if any(x.ndim != 3 or len(x) == 0 or x.shape[1:] != (6, 2) or not np.isfinite(x).all() for x in chunks):
            raise ValueError("Each group requires finite (K, 6, 2) residual paths")
        maxima = sorted(float(np.linalg.norm(x, axis=2).max()) for x in chunks)
        rank = math.ceil((len(chunks) + 1) * coverage)
        self.multiplier = maxima[rank - 1] if rank <= len(chunks) else None
        self.errors = np.concatenate(chunks)
        self.weights = np.concatenate([np.full(len(x), 1.0 / (len(x) * len(chunks))) for x in chunks])

    def probability(self, path, scale: float, center, radius: float) -> float:
        path = np.asarray(path, dtype=float)
        if path.shape != (6, 2) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Expected a (6, 2) path and positive scale")
        return float(np.clip(self.weights @ projected_hits(path + scale * self.errors, center, radius), 0.0, 1.0))


def grid_windows(windows, shape, phase: int):
    height, width = shape[:2]
    for i, (left, top, right, bottom) in enumerate(windows):
        row, col = divmod((phase + 5 * i) % 12, 4)
        w, h = right - left, bottom - top
        x, y = round((width - w) * col / 3), round((height - h) * row / 2)
        yield x, y, x + w, y + h


def covered(boxes, windows) -> int:
    windows = list(windows)
    return sum(any(l <= x and t <= y and r >= u and b >= v for l, t, r, b in windows) for x, y, u, v in boxes)


def crop_predictions(image, full, windows, detect) -> list:
    candidates = list(full)
    for left, top, right, bottom in windows:
        for bird in detect(image[top:bottom, left:right]):
            x, y, w, h = bird["bbox"]
            candidates.append({**bird, "bbox": (x + left, y + top, w, h)})
    return model.suppress_overlapping(candidates)


def _assign(birds, labels):
    """Greedy matching for xywh labels keyed by index or identity. One prediction per label."""
    remaining = dict(labels)
    assigned, extras = {}, []
    for bird in sorted(birds, key=lambda b: -b["conf"]):
        overlaps = {i: model.compute_iou(bird["bbox"], box) for i, box in remaining.items()}
        if overlaps and max(overlaps.values()) >= 0.5:
            best = max(overlaps, key=overlaps.get)
            assigned[best] = bird
            del remaining[best]
        else:
            extras.append(bird)
    return assigned, extras


def unmatched_labels(birds, boxes) -> set:
    labels = {i: (x, y, u - x, v - y) for i, (x, y, u, v) in enumerate(boxes)}
    assigned, _ = _assign(birds, labels)
    return labels.keys() - assigned.keys()


def match_boxes(birds, boxes, windows=None, sizes=None, *, baseline=None, breakdown=None):
    remaining = unmatched_labels(birds, boxes)
    hits = len(boxes) - len(remaining)
    counts = (hits, len(birds) - hits, len(remaining))
    if windows is None:
        return counts

    if sizes is not None or breakdown is not None:
        for i, (x, y, u, v) in enumerate(boxes):
            inside = covered([boxes[i]], windows)
            side = max(u - x, v - y)
            group = "under16" if side < 16 else ("16to31" if side < 32 else "32plus")
            if sizes is not None and inside:
                bucket = sizes.setdefault(group, {"labels": 0, "misses": 0})
                bucket["labels"] += 1
                bucket["misses"] += int(i in remaining)
            if breakdown is not None:
                region = "enclosed" if inside else "outside"
                row = breakdown.setdefault(group, {}).setdefault(
                    region, {"labels": 0, "full_hits": 0, "merged_hits": 0, "gained": 0, "lost": 0}
                )
                row["labels"] += 1
                row["full_hits"] += int(i not in baseline)
                row["merged_hits"] += int(i not in remaining)
                row["gained"] += int(i in baseline and i not in remaining)
                row["lost"] += int(i not in baseline and i in remaining)
    return (*counts, covered(boxes, windows), covered((boxes[i] for i in remaining), windows))


def crop_return(rows, calls):
    """Marginal matches per additional inference, including empty frames."""
    deltas = [row["selective"] - row["compact"] for row in rows]
    hits, unmatched, _ = map(int, sum(deltas))
    return dict(calls=calls, net_hits=hits, extra_unmatched=unmatched,
                net_hits_per_100_calls=100 * hits / calls if calls else None,
                extra_unmatched_per_100_calls=100 * unmatched / calls if calls else None)


def second_crop_effect(rows, boxes, windows, before, after):
    """Count label transitions only on frames that paid for a second crop."""
    for i, box in enumerate(boxes):
        if covered([box], windows[:1]):
            region = "already_enclosed"
        elif covered([box], windows[1:]):
            region = "newly_enclosed"
        else:
            region = "outside"
        counts = rows.setdefault(region, dict(recovered=0, still_missed=0, lost=0, retained=0))
        if i in before:
            outcome = "still_missed" if i in after else "recovered"
        else:
            outcome = "lost" if i in after else "retained"
        counts[outcome] += 1


def single_window(mask, *, second: bool = False) -> list:
    height, width = mask.shape
    side = min(320, height, width)
    if side == min(height, width) and height == width:
        return []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < 9 or max(w, h) > side // 2:
            continue
        rank = ((cv2.contourArea(contour) + 1) / (w * h)) * min(w, h) / max(w, h) * min(32.0, math.sqrt(w * h))
        left = min(width - side, max(0, x + (w - side) // 2))
        top = min(height - side, max(0, y + (h - side) // 2))
        candidates.append((rank, (left, top, left + side, top + side)))
    if not candidates:
        return []

    candidates.sort(key=lambda pair: -pair[0])
    best, first = candidates[0]
    if second:
        l, t, r, b = first
        for rank, other in candidates[1:]:
            if rank < 0.8 * best:
                break
            x, y, u, v = other
            if max(0, min(r, u) - max(l, x)) * max(0, min(b, v) - max(t, y)) <= side * side / 4:
                return [first, other]
    return [first]


def paired_clip_gain(rows: list, method: str, baseline: str):
    counts = np.array([row[method] for row in rows])
    base = np.array([row[baseline] for row in rows])
    labels = counts[:, 0] + counts[:, 2]
    delta, fp_delta = counts[:, 0] - base[:, 0], counts[:, 1] - base[:, 1]
    if not labels.sum():
        return None
    draws = np.random.default_rng(415).integers(len(rows), size=(2000, len(rows)))
    denom = labels[draws].sum(axis=1)
    valid = denom > 0
    gains = 100.0 * delta[draws].sum(axis=1)[valid] / denom[valid]
    return {
        "recall_gain_pp": float(100.0 * delta.sum() / labels.sum()),
        "recall_gain_95pct_pp": np.percentile(gains, [2.5, 97.5]).tolist(),
        "extra_unmatched": int(fp_delta.sum()),
        "improved_clips": int(sum(delta > 0)),
        "worsened_clips": int(sum(delta < 0)),
        "tied_clips": int(sum(delta == 0)),
    }


def grouped_split(training, development, groups):
    """Keep whole connected camera groups together for frozen checkpoint evaluation.

    A training clip cannot be unlearned. Quarantine every development clip
    connected to a training clip, even through another development clip.
    """
    train, dev = set(training), set(development)
    if not train or not dev or train & dev:
        raise ValueError("Expected nonempty, disjoint clip lists")
    parents = {clip: clip for clip in train | dev}

    def root(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for group in groups:
        clips = sorted(set(group))
        if not clips or not parents.keys() >= set(clips):
            raise ValueError("Empty group or unknown clip")
        for clip in clips[1:]:
            a, b = root(clips[0]), root(clip)
            parents[max(a, b)] = min(a, b)
    membership = {c: root(c) for c in sorted(parents)}
    exposed = {membership[c] for c in train}
    held = {c for c in dev if membership[c] not in exposed}
    return dict(train=sorted(train), validation=sorted(held), quarantine=sorted(dev - held), groups=membership)


def training_recipe():
    """Fresh stock YOLO11s run. The caller supplies isolated training and inner-validation lists."""
    return dict(imgsz=832, epochs=50, patience=12, batch=8, seed=415, deterministic=True,
                mosaic=.6, close_mosaic=10, hsv_h=.015, hsv_s=.45, hsv_v=.30,
                scale=.45, translate=.10, fliplr=.5, flipud=0.0, mixup=0.0,
                cache=False, workers=0, amp=False, single_cls=True)


def bird_crop(shape, boxes, rng, *, side=None):
    """Sample a native window around a tiny bird. Return xyxy window and all local xyxy labels.

    Reject a cut through any annotated bird instead of losing labels or keeping partial objects.
    Return None for frames without a suitable complete crop.
    """
    height, width = shape[:2]
    if side is None:
        side = rng.choice((320, 512))
    if type(side) is not int or not 0 < side <= min(width, height):
        raise ValueError("Crop must fit within the frame")
    if any(not (0 <= x < u <= width and 0 <= y < v <= height) for x, y, u, v in boxes):
        raise ValueError("Expected native xyxy boxes within the frame")
    targets = [(x, y, u, v) for x, y, u, v in boxes if max(u - x, v - y) < min(32, side)]
    if not targets:
        return None
    for _ in range(16):
        x, y, u, v = rng.choice(targets)
        lx, rx = max(0, math.ceil(u - side)), min(math.floor(x), width - side)
        ly, ry = max(0, math.ceil(v - side)), min(math.floor(y), height - side)
        if lx > rx or ly > ry:
            continue
        left, top = rng.randint(lx, rx), rng.randint(ly, ry)
        right, bottom = left + side, top + side
        local = []
        for a, b, c, d in boxes:
            if c <= left or a >= right or d <= top or b >= bottom:
                continue
            if a < left or b < top or c > right or d > bottom:
                break
            local.append((a - left, b - top, c - left, d - top))
        else:
            return (left, top, right, bottom), local
    return None


def motion_endpoint(history, fps, horizon, motion):
    """Extrapolate a fitted intercept and velocity using actual sample times."""
    if type(horizon) is not int or horizon < 1 or not math.isfinite(fps) or fps <= 0 or motion not in MOTION_MODES:
        raise ValueError("Invalid motion model, frame rate or horizon")
    seconds = horizon / fps
    if motion == "auto":
        motion = "linear3" if seconds <= .2 else "decay"
    count = 3 if motion == "linear3" else 5
    recent = list(history)[-count:]
    if len(recent) != count or any(b[0] <= a[0] for a, b in zip(recent, recent[1:])):
        raise ValueError("Expected enough observations with increasing times")
    times = np.array([t for t, _ in recent])
    fit, velocity = _linear_fit(times - times[-1], np.array([p for _, p in recent]))
    if motion == "decay":
        rate = math.log(2) / .25
        seconds = -math.expm1(-rate * seconds) / rate
    return fit + seconds * velocity, [round(t * fps) for t, _ in recent]


class ReplayAssociation:
    def __init__(self, mode: str = "hybrid", *, max_span_frames: int = 8, weak_floor=None, start_radius=None,
                 motion="linear5", horizon=5, confirm_two=False, early=False):
        if type(horizon) is not int or horizon < 1 or motion not in MOTION_MODES:
            raise ValueError("Expected positive frame horizon and known motion model")
        if early and motion not in ("linear3", "auto"):
            raise ValueError("Early forecasts require a three-point line")
        self.motion, self.horizon = motion, horizon
        self.confirm_two, self.early = confirm_two, early
        if type(max_span_frames) is not int or max_span_frames < 4:
            raise ValueError("Five observations require max_span_frames >= 4")
        if mode not in ASSOCIATION_MODES:
            raise ValueError(f"Unknown association mode: {mode}")
        if weak_floor is not None or start_radius is not None:
            if mode != "hybrid":
                raise ValueError("Secondary matching options require hybrid mode")
            if weak_floor is not None and not 0 < weak_floor < config.DETECTOR_CONFIDENCE:
                raise ValueError("weak_floor must be in (0, DETECTOR_CONFIDENCE)")
            if start_radius is not None and not 0 < start_radius < math.inf:
                raise ValueError("start_radius must be positive and finite")

        self.mode = mode
        self.max_span_frames = max_span_frames
        self.weak_floor = weak_floor
        self.start_radius = start_radius
        self.last_strong, self.tracks, self.next_id = {}, {}, 1
        self.last_index = -1

    def update(self, birds: list, index: int, fps: float, *, associations=None) -> list:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Expected positive finite FPS")
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index <= self.last_index:
            raise ValueError("Expected increasing nonnegative frame indices")
        self.last_index = index
        now = index / fps
        self.tracks = {i: t for i, t in self.tracks.items() if now - t.history[-1][0] <= config.LOST_TARGET_S + 1e-9}
        previous = list(self.tracks.values())
        weak = []
        if self.weak_floor is not None:
            self.last_strong = {i: t for i, t in self.last_strong.items() if i in self.tracks}
            weak = [b for b in birds if self.weak_floor < b["conf"] <= config.DETECTOR_CONFIDENCE]
            birds = [b for b in birds if b["conf"] > config.DETECTOR_CONFIDENCE]

        def cost(track, bird):
            if self.mode == "base":
                return track.cost(bird, now)
            last_t, last = track.history[-1]
            elapsed = now - last_t
            predicted = np.array(last)
            if len(track.history) > 1:
                first_t, first = track.history[max(0, len(track.history) - 3)]
                predicted += (np.array(last) - first) * elapsed / (last_t - first_t)
            size, old_size = max(1, *bird["bbox"][2:]), max(1, *track.target["bbox"][2:])
            if max(size, old_size) > 3 * min(size, old_size):
                return 1e9
            radius = max(10, min(40, max(size, old_size))) + 180 * elapsed
            dist = math.dist(predicted, model.bbox_center(bird["bbox"]))
            return dist / radius if dist <= radius else 1e9

        matches = {}
        if previous and birds:
            costs = [[cost(t, b) for b in birds] for t in previous]
            if self.mode in ("hybrid", "overlap"):
                valid = np.array(costs) < 1e9
                competing = (valid.sum(axis=0) > 1) | (valid.sum(axis=1)[:, None] > 1)
                for i, j in zip(*np.where(valid & competing)):
                    dist = previous[i].cost(birds[j], now)
                    if dist < 1e9:
                        elapsed = now - previous[i].history[-1][0]
                        costs[i][j] = dist / (10 + (360 if len(previous[i].history) == 1 else 180) * elapsed)
                    else:
                        costs[i][j] += 1
            rows, cols = linear_sum_assignment(costs)
            matches = {j: previous[i] for i, j in zip(rows, cols) if costs[i][j] < 1e9}

            if self.mode == "overlap":
                shared = np.zeros((len(previous), len(birds)), dtype=bool)
                for i, track in enumerate(previous):
                    if now - track.history[-1][0] <= 2 / fps + 1e-9:
                        for j, bird in enumerate(birds):
                            shared[i, j] = model.compute_iou(track.target["bbox"], bird["bbox"]) >= 0.5
                used = set(matches.values())
                for i, j in zip(*np.where(shared)):
                    track = previous[i]
                    if track in used or shared[i].sum() != 1 or shared[:, j].sum() != 1:
                        continue
                    current = matches.get(j)
                    if current and (len(current.history) > 1 or len(track.history) < 2 or now - current.history[-1][0] <= 2 / fps + 1e-9):
                        continue
                    if min(max(track.target["bbox"][2:]), max(birds[j]["bbox"][2:])) >= 96:
                        matches[j] = track

        if self.start_radius is not None and previous and birds:
            used = set(matches.values())
            choices = np.zeros((len(previous), len(birds)), dtype=bool)
            for i, track in enumerate(previous):
                if track in used or len(track.history) != 1 or abs(now - track.history[-1][0] - 1 / fps) > 1e-9:
                    continue
                old_size = max(track.target["bbox"][2:])
                for j, bird in enumerate(birds):
                    if j not in matches:
                        size = max(bird["bbox"][2:])
                        dist = math.dist(track.history[-1][1], model.bbox_center(bird["bbox"]))
                        choices[i, j] = max(old_size, size) <= 2 * min(old_size, size) and dist <= self.start_radius
            for i, j in zip(*np.where(choices)):
                if choices[i].sum() == choices[:, j].sum() == 1:
                    matches[j] = previous[i]

        if weak:
            used = set(matches.values())
            recent = [t for t in previous if t not in used and len(t.history) >= 2 and index - self.last_strong[t.number] <= 2]
            if recent:
                costs = [[cost(t, b) for b in weak] for t in recent]
                for i, j in zip(*linear_sum_assignment(costs)):
                    if costs[i][j] < 1e9:
                        matches[len(birds)] = recent[i]
                        birds.append(weak[j])

        visible = []
        for j, bird in enumerate(birds):
            track = matches.get(j)
            if track is None:
                track = model.Track(self.next_id)
                self.tracks[self.next_id] = track
                self.next_id += 1
            if self.weak_floor is not None and bird["conf"] > config.DETECTOR_CONFIDENCE:
                self.last_strong[track.number] = index
            track.history.append((now, model.bbox_center(bird["bbox"])))
            track.target = bird
            if associations is not None:
                associations.append({**bird, "track_id": track.number})
            # Retain the tentative observation for association, but never backfill a missed output.
            if self.confirm_two and (len(track.history) < 2 or round(track.history[-2][0] * fps) != index - 1):
                continue
            output = {**bird, "track_id": track.number}
            short = self.motion == "linear3" or (self.motion == "auto" and self.horizon / fps <= .2)
            needed = 3 if self.early and short else 5
            if len(track.history) >= needed and now - track.history[-needed][0] <= self.max_span_frames / fps + 1e-9:
                output["forecast"], output["observations"] = motion_endpoint(
                    track.history, fps, self.horizon, self.motion
                )
                output["horizon"] = self.horizon
            visible.append(output)
        return visible


def score_identities(labels: dict, outputs: dict, *, history_frames: int = 8, origins: list = None,
                     horizon: int = 5, associations=None) -> dict:
    """Score visible detections. Optional pre-confirmation associations verify the actual fitted history."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Expected a positive frame horizon")
    if type(history_frames) is not int or history_frames < 4:
        raise ValueError("Expected history_frames >= 4")
    truth = {}
    for index, rows in labels.items():
        boxes = {}
        for identity, x, y, u, v in rows:
            if identity is None or identity in boxes or not (x < u and y < v):
                raise ValueError("Expected unique labeled identities and valid boxes")
            boxes[identity] = (x, y, u - x, v - y)
        truth[index] = boxes

    matched = transitions = switches = gaps = fragments = recoveries = eligible = unmatched = 0
    predicted = total = tiny = tiny_hits = consistent = forecasts = 0
    owners = {}
    errors, last, previous = [], {}, None
    for index, boxes in sorted(truth.items()):
        if previous is None or index != previous + 1:
            last.clear()
        previous = index
        last = {k: v for k, v in last.items() if k in boxes}
        birds = outputs.get(index, [])
        if len({b["track_id"] for b in birds}) != len(birds):
            raise ValueError("Duplicate track_id in single frame")

        if any("forecast" in b and b.get("horizon", 5) != horizon for b in birds):
            raise ValueError("Forecast and scoring horizons differ")
        assigned, extras = _assign(birds, boxes)
        internal = assigned if associations is None else _assign(associations.get(index, []), boxes)[0]
        for key, bird in internal.items():
            owners[index, bird["track_id"]] = key
        unmatched += sum("forecast" in b for b in extras)
        forecasts += sum("forecast" in b for b in birds)
        predicted += len(birds)
        total += len(boxes)
        small = {k for k, box in boxes.items() if max(box[2:]) < 32}
        tiny += len(small)
        tiny_hits += len(small & assigned.keys())
        matched += len(assigned)
        for key in boxes:
            if key not in assigned:
                if key in last and last[key][0] == index - 1:
                    gaps += 1
                continue
            track = assigned[key]["track_id"]
            if key in last:
                frame, old = last[key]
                transitions += 1
                switches += int(track != old)
                if frame < index - 1:
                    fragments += 1
                    recoveries += int(track == old)
            last[key] = (index, track)

        for key, box in boxes.items():
            if not all(key in truth.get(t, {}) for t in range(index - history_frames, index + horizon + 1)):
                continue
            eligible += 1
            bird = assigned.get(key, {})
            target = model.bbox_center(truth[index + horizon][key])
            error = None
            coherent = False
            if "forecast" in bird:
                error = math.dist(bird["forecast"], target)
                errors.append(error)
                observations = bird.get("observations", [])
                coherent = bool(observations) and all(
                    owners.get((t, bird["track_id"])) == key for t in observations
                )
                consistent += int(coherent)
            if origins is not None:
                origins.append({
                    "frame": index, "identity": key, "side": max(box[2:]),
                    "consistent": coherent,
                    "displacement": math.dist(model.bbox_center(box), target),
                    "error": error,
                    "stationary_error": None if error is None else math.dist(model.bbox_center(bird["bbox"]), target),
                })

    return {
        "labels": total, "predicted": predicted, "tiny": tiny, "tiny_hits": tiny_hits,
        "precision": matched / predicted if predicted else None, "recall": matched / total if total else None,
        "forecasts": forecasts, "consistent": consistent,
        "matched": matched, "transitions": transitions, "switches": switches,
        "gaps": gaps, "fragments": fragments, "post_gap_matches": fragments,
        "same_id_recoveries": recoveries, "eligible": eligible, "supported": len(errors),
        "unmatched_forecast_boxes": unmatched, "errors": errors,
    }


def screen_sources(folder: Path, manifest: Path):
    """Check local development sources without opening any training videos."""
    splits = {"train": set(), "development": set()}
    links, hashes = {}, {}
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            clip, split, camera, digest = (row[k].strip() for k in ("clip", "split", "camera", "sha256"))
            if not clip or not camera or split not in splits or clip in hashes:
                raise ValueError("Expected unique clips with known cameras and train/development roles")
            digest = digest.lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Expected a SHA256 per source")
            splits[split].add(clip)
            hashes[clip] = digest
            for key in (("camera", camera), ("content", digest)):
                links.setdefault(key, []).append(clip)
    split = grouped_split(splits["train"], splits["development"], links.values())
    available = {p.stem.rpartition("_")[0] for p in folder.glob("*.png")}
    if not available or not available <= splits["development"]:
        raise ValueError("All replay clips must be listed development sources")
    eligible = available.intersection(split["validation"])
    if not eligible:
        raise ValueError("No independent development sources remain")
    seen = set()
    for clip in sorted(eligible):
        with (folder / (clip + ".mp4")).open("rb") as stream:
            hasher = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
            digest = hasher.hexdigest()
        if digest != hashes[clip] or digest in seen:
            raise ValueError("Changed or duplicate development video")
        seen.add(digest)
    return {c: split["groups"][c] for c in eligible}, len(available - eligible)


def annotations(folder: Path, stride: int = 1, *, eligible=None):
    indices, seen = {}, set()
    for path in sorted(folder.glob("*.png")):
        clip, _, frame = path.stem.rpartition("_")
        if eligible is not None and clip not in eligible:
            continue
        if not clip or not frame.isdecimal() or (clip, int(frame)) in seen:
            raise ValueError(f"Invalid clip_frame.png filename: {path.name}")
        seen.add((clip, int(frame)))
        indices.setdefault(clip, []).append((int(frame), path))
    for clip, entries in indices.items():
        for frame, path in sorted(entries)[::stride]:
            mask, boxes = read_sample(path)
            yield clip, frame, mask, boxes


def read_sample(path: Path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Unreadable mask: {path.name}")
    h, w = mask.shape
    boxes = []
    for line in path.with_suffix(".txt").read_text().splitlines():
        x, y, u, v = map(float, line.split())
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            raise ValueError(f"Invalid annotation in {path.name}")
        boxes.append((x, y, u, v))
    return mask, boxes


def replay_crops(folder: Path, weights: Path, stride: int = 1, *, sources=None, expected_sha=None) -> dict:
    """Score the marginal value of a second crop on identical development frames."""
    from itertools import groupby
    if stride < 1:
        raise ValueError("Expected a positive stride")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if (sources is None) != (expected_sha is None):
        raise ValueError("Provide both source manifest and trusted weight SHA256")
    if expected_sha is not None and digest != expected_sha.lower():
        raise ValueError("Checkpoint SHA256 mismatch")
    eligible, excluded = screen_sources(folder, sources) if sources is not None else (None, 0)
    detector, coco = _load_detector(weights)

    def detect(image):
        return find_birds(detector, coco, image)

    methods = ("full", "compact", "selective")
    effects = {}
    breakdown = {key: {} for key in methods}
    calls = dict.fromkeys(methods, 0)
    rows = []
    frames = 0
    grouped = {}
    camera_calls = {}
    membership = []
    sample_hash = hashlib.sha256()
    samples_by_clip = annotations(folder, stride, eligible=eligible)
    for clip, samples in groupby(samples_by_clip, key=lambda item: item[0]):
        video = folder / (clip + ".mp4")
        if not video.is_file():
            raise FileNotFoundError(video)
        previous_calls = calls["selective"] - calls["compact"]
        sample_hash.update(json.dumps(clip).encode())
        cap = cv2.VideoCapture(str(video.resolve()))
        counts = {key: np.zeros(3, dtype=int) for key in methods}
        pos = -1
        try:
            for _, index, mask, boxes in samples:
                while pos < index:
                    if not cap.grab():
                        raise ValueError("Clip ends before its annotations")
                    pos += 1
                ok, image = cap.retrieve()
                if not ok or image.shape[:2] != mask.shape:
                    raise ValueError("Frame and mask must match")
                sample_hash.update(json.dumps([index, mask.shape, boxes]).encode())
                sample_hash.update(mask.tobytes())
                sample_hash.update(image.tobytes())
                windows = single_window(mask, second=True)
                full = detect(image)
                # Cache raw predictions so NMS always sees the original candidates.
                raw = [detect(image[t:b, l:r]) for l, t, r, b in windows]
                for n, key in enumerate(methods):
                    crops = windows[:n]
                    cached = iter(raw)
                    birds = crop_predictions(image, full, crops, lambda _: next(cached))
                    if n == 0:
                        baseline = unmatched_labels(birds, boxes)
                    result = match_boxes(birds, boxes, crops, baseline=baseline,
                                         breakdown=breakdown[key] if n else None)
                    if len(windows) == 2:
                        if key == "compact":
                            compact_misses = unmatched_labels(birds, boxes)
                        elif key == "selective":
                            second_crop_effect(effects, boxes, windows, compact_misses,
                                               unmatched_labels(birds, boxes))
                    counts[key] += result[:3]
                    calls[key] += len(crops)
                frames += 1
        finally:
            cap.release()
        rows.append(counts)
        if eligible is not None:
            camera = eligible[clip]
            membership.append(camera)
            added = calls["selective"] - calls["compact"] - previous_calls
            camera_calls[camera] = camera_calls.get(camera, 0) + added
            totals = grouped.setdefault(eligible[clip], {k: np.zeros(3, dtype=int) for k in methods})
            for key in methods:
                totals[key] += counts[key]
    if not rows:
        raise ValueError("No sampled frames")
    report = dict(clips=len(rows), frames=frames, stride=stride, sha256=digest,
                  confidence=config.CONFIDENCE_THRESHOLD if coco else config.DETECTOR_CONFIDENCE,
                  selective_vs_compact=paired_clip_gain(rows, "selective", "compact"))
    marginal = crop_return(rows, calls["selective"] - calls["compact"])
    marginal["transitions"] = effects
    report["second_crop"] = marginal
    report["sample_sha256"] = sample_hash.hexdigest()
    report["source_screened"] = eligible is not None
    if eligible is not None:
        marginal["by_camera"] = [crop_return([row], camera_calls[camera])
                                 for camera, row in grouped.items()]
        gain = paired_clip_gain(list(grouped.values()), "selective", "compact")
        positive = sum(row["full"][0] + row["full"][2] > 0 for row in grouped.values())
        # Number cameras by first sampled clip, independent of local camera names.
        ids = {camera: i for i, camera in enumerate(grouped)}
        partition = json.dumps([ids[c] for c in membership]).encode()
        report["partition_sha256"] = hashlib.sha256(partition).hexdigest()
        report["camera_counts"] = {k: [row[k].tolist() for row in grouped.values()]
                                   for k in methods}
        report.update(excluded_clips=excluded, camera_groups=len(grouped),
                      positive_groups=int(positive),
                      camera_gain_95pct_pp=gain["recall_gain_95pct_pp"] if positive >= 2 else None)
        # Never present a clip bootstrap as independent-camera uncertainty.
        if report["selective_vs_compact"]:
            del report["selective_vs_compact"]["recall_gain_95pct_pp"]
    for key in methods:
        tp, fp, fn = map(int, sum(row[key] for row in rows))
        report[key] = dict(tp=tp, fp=fp, fn=fn, extra_calls=calls[key])
        if key != "full":
            report[key]["full_vs_merged"] = breakdown[key]
    return report


def compare_detectors(stock, candidate):
    """Pair screened development reports by sampled frames and camera membership."""
    import re
    reports = (stock, candidate)
    for report in reports:
        if report.get("source_screened") is not True:
            raise ValueError("Both replays need source screening")
        for key in ("sha256", "sample_sha256", "partition_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", report.get(key, "")):
                raise ValueError(f"Missing or invalid {key}")
        if not 0 <= report["confidence"] <= 1:
            raise ValueError("Invalid confidence")
    for key in ("sample_sha256", "partition_sha256", "camera_groups", "frames", "clips"):
        if stock[key] != candidate[key]:
            raise ValueError(f"Different replay inputs: {key}")
    if stock["sha256"] == candidate["sha256"]:
        raise ValueError("Expected different checkpoints")

    result = {name: {k: r[k] for k in ("sha256", "confidence")}
              for name, r in zip(("stock", "candidate"), reports)}
    labels = None
    for method in ("full", "compact", "selective"):
        arrays = []
        for report in reports:
            counts = np.asarray(report["camera_counts"][method])
            if (counts.shape != (stock["camera_groups"], 3) or not counts.size
                    or counts.dtype.kind != "i" or counts.min() < 0):
                raise ValueError("Expected nonnegative integer TP, FP, FN per camera")
            if counts.sum(axis=0).tolist() != [report[method][k] for k in ("tp", "fp", "fn")]:
                raise ValueError("Totals disagree with camera counts")
            support = counts[:, 0] + counts[:, 2]
            if labels is not None and not np.array_equal(labels, support):
                raise ValueError("Different label counts per camera")
            labels = support
            arrays.append(counts)
        rows = [dict(old=a, new=b) for a, b in zip(*arrays)]
        gain = paired_clip_gain(rows, "new", "old")
        if gain is None:
            gain = dict(recall_gain_pp=None, extra_unmatched=candidate[method]["fp"] - stock[method]["fp"])
        if np.count_nonzero(labels) < 2:
            gain["recall_gain_95pct_pp"] = None
        result[method] = {k.replace("_clips", "_groups"): v for k, v in gain.items()}
    result.update(camera_groups=len(labels), positive_groups=int(np.count_nonzero(labels)),
                  labels=int(labels.sum()), sample_sha256=stock["sample_sha256"])
    return result


def compare_crops(folder: Path) -> dict:
    clips = {}
    calls = frames = 0
    for clip, frame, mask, boxes in annotations(folder):
        windows = model.motion_windows(mask, mask.shape)
        frames += 1
        calls += len(windows)
        counts = clips.setdefault(clip, np.zeros(14, dtype=int))
        counts[0] += len(boxes)
        counts[1] += covered(boxes, windows)
        for phase in range(12):
            counts[2 + phase] += covered(boxes, grid_windows(windows, mask.shape, phase + int(frame)))

    rows = np.array([c for c in clips.values() if c[0]])
    if not len(rows):
        raise ValueError("No annotated birds")
    totals = rows.sum(axis=0)
    delta = rows[:, 1] - rows[:, 2:].mean(axis=1)
    result = {
        "clips": len(clips), "positive_clips": len(rows), "frames": frames,
        "boxes": int(totals[0]), "crops_per_method": calls, "motion": int(totals[1]),
        "grid_by_phase": totals[2:].tolist(), "grid_mean": float(totals[2:].mean()),
        "motion_wins": int(sum(delta > 0)), "ties": int(sum(delta == 0)),
        "gain_pp": 100.0 * delta.sum() / totals[0],
    }
    if len(rows) > 1:
        draws = np.random.default_rng(415).integers(len(rows), size=(2000, len(rows)))
        gains = 100.0 * delta[draws].sum(axis=1) / rows[draws, 0].sum(axis=1)
        result["gain_95pct_pp"] = np.percentile(gains, [2.5, 97.5]).tolist()
    return result


def _reference_focal(pixels, distance_m, width, hfov_deg):
    if not all(map(math.isfinite, (pixels, distance_m, width, hfov_deg))) or (
        pixels < 0 or distance_m <= 0 or width <= 0 or not 0 < hfov_deg < 180
    ):
        raise ValueError("Expected a nonnegative error, positive depth and width, and HFOV in (0, 180)")
    return width / (2 * math.tan(math.radians(hfov_deg) / 2))


def pixel_error(pixels, distance_m, *, width=1280, hfov_deg=60):
    """Illustrative pinhole conversion on a frontoparallel plane at an assumed depth."""
    f = _reference_focal(pixels, distance_m, width, hfov_deg)
    meters = distance_m * pixels / f
    return dict(percent_width=100 * pixels / width, meters=meters, feet=meters / .3048, inches=meters / .0254)


def stereo_error(pixels, baseline_m, distance_m, *, width=1280, hfov_deg=60):
    """Simulate independent, fixed-length image errors in two rectified views.

    Put the point on the central axis between cameras. Each camera observes
    the point with an error of the given magnitude in a uniform direction.
    Integrate over both angles. A disparity near zero has no finite mean
    depth error under this model, so also report the valid-only median.
    """
    f = _reference_focal(pixels, distance_m, width, hfov_deg)
    if not math.isfinite(baseline_m) or baseline_m <= 0:
        raise ValueError("Baseline must be positive and finite")
    disparity = f * baseline_m / distance_m
    a = (np.arange(256) + .5) * (2 * np.pi / 256)
    dx, dy = pixels * np.cos(a), pixels * np.sin(a)
    d = disparity + dx[:, None] - dx
    valid = d > 0
    z = f * baseline_m / d[valid]
    # Mean of the two principal-point offsets, in the midpoint camera frame.
    x = (dx[:, None] + dx)[valid] * z / (2 * f)
    y = (dy[:, None] + dy)[valid] * z / (2 * f)
    error = np.sqrt(x**2 + y**2 + (z - distance_m)**2)
    # The continuous angular distribution reaches the triangulation singularity.
    avg = float(error.mean()) if disparity > 2 * pixels else None
    med = float(np.median(error))
    # First-order RMS about the true disparity, reliable only for small disparity perturbations.
    rms = math.hypot(distance_m * pixels / (math.sqrt(2) * f), distance_m * pixels / disparity)
    return dict(disparity_px=disparity, invalid_fraction=float((~valid).mean()),
                linear_rms_m=rms, linear_rms_ft=rms / .3048,
                mean_m=avg, mean_ft=None if avg is None else avg / .3048,
                median_m=med, median_ft=med / .3048)


class TrainingRecipeTests(unittest.TestCase):
    def test_random_crop_is_repeatable_and_keeps_neighbor_labels(self):
        boxes = [(0, 0, 8, 6), (90, 70, 130, 100), (1100, 550, 1180, 680)]
        window, local = bird_crop((720, 1280), boxes, random.Random(5))
        self.assertIn(window, [(0, 0, 320, 320), (0, 0, 512, 512)])
        self.assertEqual(local, boxes[:2])
        boxes = [(690, 400, 700, 410)]
        result = bird_crop((720, 1280), boxes, random.Random(415))
        self.assertEqual(result, bird_crop((720, 1280), boxes, random.Random(415)))
        (x, y, u, v), [(a, b, c, d)] = result
        self.assertEqual((a+x, b+y, c+x, d+y), boxes[0])
        self.assertEqual(u-x, v-y)

    def test_partial_neighbors_and_non_tiny_targets_are_rejected(self):
        size = (720, 1280)
        self.assertIsNone(bird_crop(size, [(0, 0, 32, 31)], random.Random(4)))
        self.assertIsNone(bird_crop(size, [(0, 0, 8, 8), (300, 0, 350, 80)], random.Random(4), side=320))
        with self.assertRaises(ValueError):
            bird_crop(size, [(-1, 0, 8, 8)], random.Random(4))
        with self.assertRaises(ValueError):
            bird_crop(size, [], random.Random(4), side=721)
        options = training_recipe()
        self.assertLess(options["close_mosaic"], options["epochs"])
        self.assertGreater(options["mosaic"], 0)
        self.assertTrue(all(options[k] > 0 for k in ("scale", "hsv_h", "hsv_s", "hsv_v")))


class GeometryErrorTests(unittest.TestCase):
    def test_small_error_stereo_and_singularity(self):
        # f = 50, nominal disparity = 10. Independent directions give disparity RMS = 0.1 px.
        result = stereo_error(.1, 2, 10, width=100, hfov_deg=90)
        self.assertAlmostEqual(result["linear_rms_m"], math.sqrt(.1**2 + .02**2/2))
        self.assertEqual(result["invalid_fraction"], 0)
        self.assertLess(result["mean_m"], result["linear_rms_m"])
        edge = stereo_error(result["disparity_px"]/2, 2, 10, width=100, hfov_deg=90)
        self.assertIsNone(edge["mean_m"])
        self.assertGreater(edge["median_m"], 0)

    def test_pixel_units_and_scale(self):
        a = pixel_error(16, 100)
        self.assertEqual(a["percent_width"], 1.25)
        self.assertAlmostEqual(a["meters"], 2.5 / math.sqrt(3))
        self.assertAlmostEqual(a["inches"], a["feet"] * 12)
        self.assertAlmostEqual(pixel_error(16, 200)["meters"], 2 * a["meters"])
        self.assertAlmostEqual(pixel_error(20, 10, width=100, hfov_deg=90)["meters"], 4)

    def test_stereo_baseline_and_zero_disparity_limit(self):
        self.assertAlmostEqual(stereo_error(0, 5, 100)["mean_m"], 0, places=10)
        near = stereo_error(6.28, 10, 50)
        far = stereo_error(6.28, 10, 150)
        self.assertLess(near["mean_m"], far["mean_m"])
        self.assertLess(near["mean_m"], stereo_error(6.28, 2, 50)["mean_m"])
        self.assertAlmostEqual(near["mean_ft"] * .3048, near["mean_m"])
        unstable = stereo_error(16, 2, 300)
        self.assertIsNone(unstable["mean_m"])
        self.assertGreater(unstable["invalid_fraction"], 0)
        self.assertGreater(unstable["median_ft"], 0)
        self.assertEqual(near, stereo_error(6.28, 10, 50))

    def test_reject_invalid_camera_parameters(self):
        for kw in (dict(width=0), dict(hfov_deg=0), dict(hfov_deg=180), dict(width=math.inf)):
            with self.assertRaises(ValueError):
                pixel_error(1, 10, **kw)
        for args in ((-1, 2, 50), (math.nan, 2, 100), (1, 0, 5), (2, 5, -1)):
            with self.assertRaises(ValueError):
                stereo_error(*args)


class GroupTests(unittest.TestCase):
    def test_duplicate_content_links_an_entire_camera_to_training(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = folder / "sources.csv"
            def sha(name):
                return hashlib.sha256(name.encode()).hexdigest()
            manifest.write_text("clip,split,camera,sha256\n"
                                f"a,train,north,{sha('a')}\n"
                                f"b,development,south,{sha('a')}\n"
                                f"c,development,south,{sha('c')}\n"
                                f"d,development,west,{sha('d')}\n")
            for name in "bcd":
                (folder / f"{name}_0.png").touch()
            (folder / "d.mp4").write_bytes(b"d")
            self.assertEqual(screen_sources(folder, manifest), ({"d": "d"}, 2))
            (folder / "d.mp4").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                screen_sources(folder, manifest)
            (folder / "unknown_0.png").touch()
            with self.assertRaisesRegex(ValueError, "listed development"):
                screen_sources(folder, manifest)

    def test_wrong_digest_stops_before_loading_weights(self):
        with TemporaryDirectory() as tmp:
            weights = Path(tmp) / "bad.pt"
            weights.write_bytes(b"changed")
            with patch(__name__ + "._load_detector") as load:
                with self.assertRaisesRegex(ValueError, "Checkpoint"):
                    replay_crops(Path(tmp), weights, sources=Path(tmp)/"missing", expected_sha="a"*64)
                load.assert_not_called()

    def test_quarantine_includes_indirect_camera_links(self):
        groups = [["a", "b"], ["c", "b"], ["f", "e"]]
        split = grouped_split(["a"], ["b", "c", "e", "f"], groups)
        self.assertEqual(split["quarantine"], ["b", "c"])
        self.assertEqual(split["validation"], ["e", "f"])
        self.assertEqual(split["groups"]["e"], split["groups"]["f"])
        self.assertEqual(split, grouped_split(["a"], ["b", "c", "e", "f"], reversed(groups)))
        for train, dev, links in [(["a"], ["a"], []), (["a"], ["b"], [["a", "unlisted"]])]:
            with self.assertRaises(ValueError):
                grouped_split(train, dev, links)


class MotionReplayTests(unittest.TestCase):
    @staticmethod
    def bird(x, score=.8):
        return {"bbox": (x, 5, 10, 10), "conf": score}

    def test_short_line_uses_times_and_latest_three_points(self):
        replay = paced_tracker("fast-start", motion="auto", horizon=6)
        for i in (0, 1, 2, 5, 6):
            b = replay.update([self.bird(2*i + (2 if i < 2 else 0))], i, 30)[0]
            if i < 6:
                self.assertNotIn("forecast", b)
        self.assertEqual(b["observations"], [2, 5, 6])
        np.testing.assert_allclose(b["forecast"], [29, 10])

    def test_decay_auto_and_horizon_mismatch(self):
        tracker = paced_tracker("both-stages", motion="auto", horizon=25, early=True)
        labels = {i: [(1, 3*i, 5, 3*i + 10, 15)] for i in range(34)}
        out = {i: tracker.update([self.bird(3*i)], i, 25) for i in range(9)}
        self.assertNotIn("forecast", out[3][0])
        expected = 29 + 75 * (1 - 2**-4) * .25 / math.log(2)
        np.testing.assert_allclose(out[8][0]["forecast"], [expected, 10])
        with self.assertRaises(ValueError):
            score_identities(labels, out)
        result = score_identities(labels, out, horizon=25)
        self.assertEqual((result["eligible"], result["supported"]), (1, 1))
        self.assertAlmostEqual(result["errors"][0], 104 - expected)
        labels[25] = []
        self.assertEqual(score_identities(labels, out, horizon=25)["eligible"], 0)

    def test_fast_start_then_weak_then_confirmation_reset(self):
        tr = paced_tracker("both-stages", motion="linear3", early=True, confirm_two=True)
        self.assertEqual(tr.update([self.bird(1)], 0, 25), [])
        self.assertEqual(tr.update([self.bird(41)], 1, 25)[0]["track_id"], 1)
        b = tr.update([self.bird(81, .1), self.bird(500, .1)], 2, 25)
        self.assertEqual(len(b), 1)
        self.assertEqual(b[0]["track_id"], 1)
        np.testing.assert_allclose(b[0]["forecast"], [286, 10])
        self.assertEqual(tr.update([self.bird(161)], 4, 25), [])
        self.assertEqual(tr.update([self.bird(201)], 5, 25)[0]["track_id"], 1)
        self.assertEqual(tr.next_id, 2)

    def test_reject_invalid_replay_options(self):
        for options in (dict(horizon=0), dict(horizon=True), dict(motion="bad"), dict(early=True)):
            with self.assertRaises(ValueError):
                paced_tracker("hybrid", **options)
        with self.assertRaises(ValueError):
            paced_tracker("hybrid").update([], 3, math.inf)

    def test_no_repeated_frames_and_fixed_length_fit(self):
        track = paced_tracker("fast-start", confirm_two=True)
        track.update([self.bird(0)], 0, 25)
        with self.assertRaises(ValueError):
            track.update([self.bird(1)], 0, 25)
        history = [(i / 25, (i, 2*i)) for i in range(7)]
        pos, used = motion_endpoint(history, 25, 5, "linear5")
        np.testing.assert_allclose(pos, [11, 22])
        self.assertEqual(used, [2, 3, 4, 5, 6])
        for invalid in ([], history[:4], history[:4] + [history[3]]):
            with self.assertRaises(ValueError):
                motion_endpoint(invalid, 25, 5, "decay")


class KinematicsTests(unittest.TestCase):
    def test_tortuosity_distinguishes_straight_and_looping_paths(self):
        straight = [(i * 10.0, 20.0) for i in range(8)]
        self.assertAlmostEqual(compute_tortuosity(straight), 1.0)
        loop = [(math.cos(a) * 40.0, math.sin(a) * 40.0) for a in np.linspace(0, 2 * math.pi, 16)]
        self.assertLess(compute_tortuosity(loop), 0.1)

    def test_time_to_collision_and_risk_score(self):
        cx, cy = config.TURBINE_CENTER
        r = config.ROTOR_RADIUS_PX
        self.assertEqual(time_to_collision(cx, cy, 0.0, 0.0), 0.0)
        self.assertAlmostEqual(time_to_collision(cx - r - 100.0, cy, 20.0, 0.0), 5.0)
        self.assertTrue(math.isinf(time_to_collision(cx - r - 100.0, cy, -20.0, 0.0)))

        target = {"protected": True}
        inside = {"distance": r - 5.0, "ttc": 0.0, "tortuosity": 0.9}
        self.assertEqual(risk_score(target, inside), 1.0)
        self.assertEqual(risk_score(None, None, curtailing=True), 0.75)

    def test_curtail_switch_and_turbine_response(self):
        switch = CurtailSwitch(hold_s=2.0)
        self.assertTrue(switch.update(True, 0.5))
        self.assertEqual(switch.events, 1)
        self.assertTrue(switch.update(False, 1.0))
        self.assertFalse(switch.update(False, 1.5))

        turbine = Turbine()
        turbine.set_feathered(True)
        for _ in range(10):
            turbine.step(0.5)
        self.assertGreater(turbine.pitch, config.PITCH_OPERATING_DEG)
        self.assertLess(turbine.rpm, config.NOMINAL_RPM)


class SingleWindowTests(unittest.TestCase):
    def test_selective_crop_needs_distinct_competitive_motion(self):
        mask = np.zeros((720, 1280), np.uint8)
        mask[200:220, 200:220] = 255
        mask[200:220, 260:280] = 255
        mask[400:405, 900:905] = 255
        first = single_window(mask)
        self.assertEqual(single_window(mask, second=True), first)
        mask[400:419, 900:919] = 255
        pair = single_window(mask, second=True)
        self.assertEqual(pair[:1], first)
        self.assertEqual(len(pair), 2)
        self.assertTrue(pair[1][0] <= 900 < pair[1][2])

    def test_size_counts_follow_unique_enclosed_labels(self):
        boxes = [(0, 0, 15, 8), (20, 0, 36, 10), (40, 0, 72, 8), (90, 0, 110, 9)]
        sizes = {}
        match_boxes([{"bbox": (20, 0, 16, 10), "conf": 0.7}], boxes, [(0, 0, 100, 100)] * 2, sizes)
        self.assertEqual(sizes, {
            "under16": {"labels": 1, "misses": 1},
            "16to31": {"labels": 1, "misses": 0},
            "32plus": {"labels": 1, "misses": 1},
        })

    def test_second_crop_cost_includes_losses_and_empty_frames(self):
        lost = dict(compact=np.array([1, 0, 0]), selective=np.array([0, 0, 1]))
        quiet = dict(compact=np.array([0, 1, 0]), selective=np.zeros(3, dtype=int))
        result = crop_return([lost, quiet], 4)
        self.assertEqual(result["net_hits_per_100_calls"], -25)
        self.assertEqual(result["extra_unmatched_per_100_calls"], -25)
        same = dict(compact=quiet["compact"], selective=quiet["compact"])
        self.assertIsNone(crop_return([same], 0)["net_hits_per_100_calls"])

    def test_second_crop_overlap_and_partial_coverage(self):
        boxes = [(x, 0, x + 10, 10) for x in (10, 25, 40, 55)]
        rows = {}
        second_crop_effect(rows, boxes, [(0, 0, 30, 20), (10, 0, 60, 20)],
                           {1, 2}, {0, 2})
        self.assertEqual(rows["already_enclosed"]["lost"], 1)
        self.assertEqual(rows["newly_enclosed"]["recovered"], 1)
        self.assertEqual(rows["newly_enclosed"]["still_missed"], 1)
        self.assertEqual(rows["outside"]["retained"], 1)

    def test_enclosed_vs_outside_match_breakdown(self):
        boxes = [(x, 0, x + 10, 10) for x in (0, 20, 40, 60)]
        birds = [{"bbox": (x, 0, 10, 10), "conf": 0.8} for x in (0, 20, 40)]
        baseline = unmatched_labels([birds[0], birds[2]], boxes)
        rows = {}
        match_boxes(birds[:2], boxes, [(0, 0, 45, 20)], baseline=baseline, breakdown=rows)
        self.assertEqual(rows["under16"]["enclosed"], {"labels": 2, "full_hits": 1, "merged_hits": 2, "gained": 1, "lost": 0})
        self.assertEqual(rows["under16"]["outside"], {"labels": 2, "full_hits": 1, "merged_hits": 0, "gained": 0, "lost": 1})

    def test_compact_motion_and_border_clamping(self):
        mask = np.zeros((720, 1280), np.uint8)
        mask[200:205, 200:320] = 255
        mask[400:412, 900:912] = 255
        left, top, right, bottom = single_window(mask)[0]
        self.assertTrue(left <= 900 < right and top <= 400 < bottom)
        self.assertEqual((right - left, bottom - top), (320, 320))

        border = np.zeros((720, 1280), np.uint8)
        border[-15:, -15:] = 255
        border[:5, :5] = 255
        self.assertEqual(single_window(border), [(960, 400, 1280, 720)])

    def test_skip_noise_and_camera_sweeps(self):
        mask = np.zeros((720, 1280), np.uint8)
        mask[10:12, 20:22] = 255
        self.assertEqual(single_window(mask), [])
        mask.fill(255)
        self.assertEqual(single_window(mask), [])


class IdentityTests(unittest.TestCase):
    def test_score_preconfirmation_and_mixed_identity_observations(self):
        labels = {i: [(1, 0, 0, 10, 10)] for i in range(14)}
        tracker = paced_tracker("both-stages", motion="auto", early=True, confirm_two=True)
        outputs, internal = {}, {}
        for i in range(6, 9):
            internal[i] = []
            outputs[i] = tracker.update([{"bbox": (0, 0, 10, 10), "conf": .95}], i, 25,
                                        associations=internal[i])
        self.assertEqual(outputs[6], [])
        self.assertEqual(len(internal[6]), 1)
        s = score_identities(labels, outputs, associations=internal)
        self.assertEqual((s["predicted"], s["matched"], s["tiny_hits"], s["tiny"]), (2, 2, 2, 14))
        self.assertEqual((s["precision"], s["recall"], s["consistent"]), (1, 2 / 14, 1))
        self.assertEqual(score_identities(labels, outputs)["consistent"], 0)
        labels[6].append((2, 30, 0, 40, 10))
        internal[6][0]["bbox"] = (30, 0, 10, 10)
        mixed = score_identities(labels, outputs, associations=internal)
        self.assertEqual((mixed["supported"], mixed["consistent"]), (1, 0))
        self.assertAlmostEqual(mixed["errors"][0], 0.0)
        self.assertIsNone(score_identities({}, {})["precision"])

    @staticmethod
    def bird(track, x=0, **extra):
        return {"track_id": track, "bbox": (x, 0, 10, 10), "conf": 0.9, **extra}

    def test_gap_recovery_switch_and_terminal_loss(self):
        labels = {i: [(1, 0, 0, 10, 10)] for i in range(7)}
        out = {0: [self.bird(6)], 2: [self.bird(6)], 5: [self.bird(7)]}
        res = score_identities(labels, out)
        self.assertEqual((res["gaps"], res["fragments"], res["same_id_recoveries"]), (3, 2, 1))
        self.assertEqual((res["transitions"], res["switches"]), (2, 1))

    def test_reordered_labels_and_duplicate_forecast(self):
        a, b = (10, 0, 0, 10, 10), (20, 30, 0, 40, 10)
        labels = {i: [a, b] if i % 2 == 0 else [b, a] for i in range(14)}
        self.assertEqual(score_identities(labels, {}, history_frames=10)["eligible"], 0)
        dup = {**self.bird(4, forecast=(5, 5)), "conf": 0.5}
        out = {
            8: [dup, self.bird(2, 30, forecast=(38, 9)), self.bird(1)],
            9: [self.bird(1, 30), self.bird(2)],
        }
        res = score_identities(labels, out)
        self.assertEqual((res["eligible"], res["supported"], res["errors"]), (2, 1, [5.0]))
        self.assertEqual((res["matched"], res["switches"], res["unmatched_forecast_boxes"]), (4, 2, 1))

    def test_missing_annotation_breaks_continuity(self):
        labels = {i: [(1, 0, 0, 10, 10)] for i in range(14)}
        labels[7] = []
        out = {6: [self.bird(1)], 7: [self.bird(1, forecast=(5, 5))], 8: [self.bird(3)]}
        res = score_identities(labels, out)
        self.assertEqual((res["transitions"], res["eligible"], res["unmatched_forecast_boxes"]), (0, 0, 1))
        labels[7] = labels[6] * 2
        with self.assertRaises(ValueError):
            score_identities(labels, out)


class AssociationTests(unittest.TestCase):
    @staticmethod
    def bird(x, size=12, conf=0.8):
        return {"bbox": (x, 10, size, size), "conf": conf}

    def test_weak_boxes_need_two_observations_and_recent_strong_support(self):
        tracker = ReplayAssociation("hybrid", weak_floor=0.05)
        weak = self.bird(30, conf=0.1)
        self.assertEqual(tracker.update([weak], 0, 25), [])
        tracker.update([self.bird(30)], 1, 25)
        self.assertEqual(tracker.update([weak], 2, 25), [])
        tracker.update([self.bird(30)], 3, 25)
        for i in (4, 5):
            boxes = tracker.update([weak, {**weak, "bbox": (400, 0, 12, 12)}], i, 25)
            self.assertEqual([b["track_id"] for b in boxes], [1])
        self.assertEqual(tracker.update([weak], 6, 25), [])
        self.assertEqual(tracker.next_id, 2)

    def test_strong_assignment_precedes_weak_and_respects_floor(self):
        tracker = ReplayAssociation("hybrid", weak_floor=0.05)
        for i in range(4):
            tracker.update([self.bird(30), self.bird(110)], i, 25)
        boxes = [self.bird(30, conf=0.11), self.bird(40), self.bird(110, conf=0.05)]
        out = tracker.update(boxes, 4, 25)
        self.assertEqual([(b["track_id"], b["conf"]) for b in out], [(1, 0.8)])
        self.assertIn("forecast", out[0])
        out = tracker.update([self.bird(110, conf=0.25)], 5, 25)
        self.assertEqual(out[0]["track_id"], 2)
        self.assertIn("forecast", out[0])
        for i in range(6, 20):
            tracker.update([], i, 25)
        self.assertEqual(tracker.last_strong, {})

    def test_unique_fast_start_only_links_adjacent_singletons(self):
        cases = [
            ([0], [90], 1, [1]), ([0], [101], 1, [2]), ([0], [90], 2, [2]),
            ([0], [80, 90], 1, [2, 3]), ([0, 10], [90], 1, [3]), ([0], [90, 4], 1, [2, 1]),
        ]
        for previous, current, step, expected in cases:
            tracker = ReplayAssociation("hybrid", start_radius=100)
            tracker.update([self.bird(x) for x in previous], 0, 25)
            out = tracker.update([self.bird(x) for x in current], step, 25)
            self.assertEqual([b["track_id"] for b in out], expected)
        tracker = ReplayAssociation("hybrid", start_radius=100)
        tracker.update([self.bird(0)], 0, 25)
        self.assertEqual(tracker.update([self.bird(60, 36)], 1, 25)[0]["track_id"], 2)

    def test_invalid_secondary_match_configuration(self):
        for mode, opts in [
            ("base", {"weak_floor": 0.1}),
            ("overlap", {"start_radius": 100}),
            ("hybrid", {"weak_floor": 0.25}),
            ("hybrid", {"weak_floor": 0}),
            ("hybrid", {"start_radius": float("nan")}),
        ]:
            with self.assertRaises(ValueError):
                ReplayAssociation(mode, **opts)

    def test_slow_inference_spreads_five_observations(self):
        with self.assertRaises(ValueError):
            ReplayAssociation(max_span_frames=3)
        for span in (8, 9):
            tracker = ReplayAssociation("hybrid", max_span_frames=span)
            for i in (0, 2, 4, 6, 9):
                bird = tracker.update([self.bird(i)], i, 25)[0]
            self.assertEqual("forecast" in bird, span == 9)
            if span == 9:
                np.testing.assert_allclose(bird["forecast"], (20, 16))

    def test_gap_expiration_and_unique_ids(self):
        for mode in ASSOCIATION_MODES:
            tracker = ReplayAssociation(mode)
            identity = tracker.update([self.bird(20)], 0, 25)[0]["track_id"]
            tracker.update([], 1, 25)
            self.assertEqual(tracker.update([self.bird(24)], 2, 25)[0]["track_id"], identity)
            self.assertNotEqual(tracker.update([self.bird(24)], 16, 25)[0]["track_id"], identity)

        tracker = ReplayAssociation("hybrid")
        tracker.update([self.bird(20)], 0, 25)
        out = tracker.update([self.bird(23), self.bird(24)], 1, 25)
        self.assertEqual(len({b["track_id"] for b in out}), 2)

    def test_overlap_recovery_and_ambiguity_guards(self):
        for mode, expected in (("hybrid", 2), ("overlap", 1)):
            tracker = ReplayAssociation(mode)
            tracker.update([self.bird(0, 300)], 0, 25)
            self.assertEqual(tracker.update([self.bird(90, 300)], 1, 25)[0]["track_id"], expected)

        for old, new, frame in [([0, 180], [90], 1), ([90], [0, 180], 1), ([0], [90], 3), ([0], [120], 1)]:
            tracker = ReplayAssociation("overlap")
            tracker.update([self.bird(x, 300) for x in old], 0, 25)
            ids = [b["track_id"] for b in tracker.update([self.bird(x, 300) for x in new], frame, 25)]
            self.assertTrue(all(k > len(old) for k in ids))
            self.assertEqual(len(set(ids)), len(ids))

        tracker = ReplayAssociation("overlap")
        tracker.update([self.bird(0, 300), self.bird(90, 300)], 0, 25)
        for i in (1, 2):
            tracker.update([self.bird(0, 300)], i, 25)
        self.assertEqual(tracker.update([self.bird(90, 300)], 3, 25)[0]["track_id"], 1)

        tracker = ReplayAssociation("overlap")
        tracker.update([self.bird(0, 300)], 0, 25)
        birds = tracker.update([self.bird(90, 300), self.bird(2, 300)], 1, 25)
        self.assertEqual([b["track_id"] for b in birds], [2, 1])

    def test_competing_tracks_follow_direction_when_order_flips(self):
        tracker = ReplayAssociation("hybrid")
        for i in range(5):
            dets = sorted([self.bird(5 * i), self.bird(32 - 5 * i)], key=lambda b: b["bbox"])
            out = tracker.update(dets, i, 25)
        self.assertEqual([b["track_id"] for b in out], [2, 1])


class ReplayTests(unittest.TestCase):
    def test_pilot_size_and_confidence_are_local_to_call(self):
        pilot = Mock(names={0: "bird"})
        pilot.predict.return_value = [Mock(boxes=[])]
        frame = np.zeros((320, 320, 3), np.uint8)
        low = paced_tracker("weak").weak_floor
        self.assertEqual(paced_tracker("fast-start").start_radius, 100)

        find_birds(pilot, False, frame, pilot_size=512, pilot_confidence=low)
        find_birds(pilot, False, frame)
        self.assertEqual([c.kwargs["conf"] for c in pilot.predict.call_args_list], [0.05, config.DETECTOR_CONFIDENCE])
        self.assertEqual([c.kwargs["imgsz"] for c in pilot.predict.call_args_list], [512, 320])

        with self.assertRaises(ValueError):
            find_birds(pilot, False, frame, pilot_confidence=low)
        with self.assertRaises(ValueError):
            paced_tracker("unknown")

        stock = Mock(names={14: "bird"})
        with self.assertRaises(ValueError):
            find_birds(stock, True, frame, pilot_size=832)
        stock.predict.assert_not_called()

    def test_box_matching_and_crop_merging(self):
        boxes = [(10, 20, 30, 40)]
        half = {"bbox": (10, 20, 10, 20), "conf": 0.8}
        self.assertEqual(match_boxes([half, half], boxes), (1, 1, 0))
        self.assertEqual(match_boxes([half], []), (0, 1, 0))
        self.assertEqual(match_boxes([], boxes), (0, 0, 1))

        three = [(0, 0, 10, 10), (2, 0, 12, 10), (40, 0, 50, 10)]
        bird = {"bbox": (2, 0, 10, 10), "conf": 0.9}
        self.assertEqual(match_boxes([bird], three, [(0, 0, 10, 10)] * 2), (1, 0, 2, 1, 1))

        image = np.zeros((80, 160, 3), np.uint8)
        full = [{"bbox": (100, 45, 12, 12), "conf": 0.6}]
        merged = crop_predictions(image, full, [(90, 40, 150, 80)], lambda _: [{"bbox": (10, 5, 12, 12), "conf": 0.9}])
        self.assertEqual(merged, [{"bbox": (100, 45, 12, 12), "conf": 0.9}])

    def test_paired_clip_gain_and_numeric_sampling(self):
        rows = [{"new": [5, 1, 5], "old": [3, 0, 7]}, {"new": [0, 4, 0], "old": [0, 1, 0]}]
        gain = paired_clip_gain(rows, "new", "old")
        self.assertEqual((gain["recall_gain_pp"], gain["extra_unmatched"], gain["improved_clips"]), (20.0, 4, 1))

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("a_10", "a_2", "a_9", "b_3"):
                (folder / f"{name}.png").touch()
            with patch.object(sys.modules[__name__], "read_sample", return_value=(None, [])):
                selected = [(c, i) for c, i, _, _ in annotations(folder, 2)]
            self.assertEqual(selected, [("a", 2), ("a", 10), ("b", 3)])


class GridTests(unittest.TestCase):
    def test_rotating_grid_and_crop_comparison(self):
        windows = [(0, 0, 320, 320), (45, 49, 565, 460), (60, 80, 400, 400)]
        locations = set()
        for phase in range(12):
            grid = list(grid_windows(windows, (720, 1280), phase))
            locations.add(grid[0][:2])
            for (x, y, u, v), (a, b, c, d) in zip(grid, windows):
                self.assertEqual((u - x, v - y), (c - a, d - b))
                self.assertTrue(0 <= x < u <= 1280 and 0 <= y < v <= 720)
        self.assertEqual(len(locations), 12)
        self.assertEqual(covered([(0, 0, 20, 10), (60, 60, 110, 90)], [(0, 0, 100, 100)] * 2), 1)

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mask = np.zeros((720, 1280), np.uint8)
            cv2.imwrite(str(folder / "quiet_0.png"), mask)
            with self.assertRaises(FileNotFoundError):
                compare_crops(folder)
            (folder / "quiet_0.txt").write_text("20 20 30 30")
            mask[20:30, 20:30] = 255
            cv2.imwrite(str(folder / "moving_1.png"), mask)
            (folder / "moving_1.txt").write_text("20 20 30 30")
            res = compare_crops(folder)
            self.assertEqual((res["boxes"], res["motion"], res["crops_per_method"]), (2, 1, 1))
            self.assertAlmostEqual(res["grid_mean"], 1 / 12)


class TelemetryFileTests(unittest.TestCase):
    def test_existing_log_stops_before_opening_video(self):
        with TemporaryDirectory() as tmp, patch("main.available_trackers", return_value=["MIL"]), \
                patch("main.open_video") as capture:
            log = Path(tmp) / "flight.csv"
            log.write_bytes(b"keep me")
            with self.assertRaisesRegex(SystemExit, "Log already exists"):
                main.process_video(Mock(tracker="MIL", log=log))
            capture.assert_not_called()
            self.assertEqual(log.read_bytes(), b"keep me")

    def test_two_runs_cannot_claim_same_log_and_fresh_log_closes(self):
        with TemporaryDirectory() as tmp, patch("main.available_trackers", return_value=["MIL"]), \
                patch("main.open_video") as capture, patch("main.FrameClock"), \
                patch("main.load_model") as load, patch("main.Monitor") as monitor:
            log = Path(tmp) / "flight.csv"
            args = Mock(tracker="MIL", log=log, source="flight.mp4", turbine=None, pick_turbine=False, model="det.pt", serial=None)
            load.side_effect = lambda _: (log.write_text("first recording"), (Mock(), False))[1]
            with self.assertRaisesRegex(SystemExit, "Log already exists"):
                main.process_video(args)
            capture.return_value.release.assert_called_once()
            monitor.assert_not_called()
            self.assertEqual(log.read_text(), "first recording")

        with TemporaryDirectory() as tmp, patch("main.available_trackers", return_value=["MIL"]), \
                patch("main.open_video") as capture, patch("main.FrameClock"), \
                patch("main.load_model", return_value=(Mock(), False)), patch("main.Monitor"), \
                patch("builtins.print"):
            log = Path(tmp) / "new" / "flight.csv"
            args = Mock(tracker="MIL", log=log, source="flight.mp4", turbine=None, pick_turbine=False, headless=True, serial=None, stabilize=False)
            capture.return_value.read.return_value = (False, None)
            main.process_video(args)
            self.assertEqual(log.read_text().strip().split(","), main.CSV_COLUMNS)


class DisplayGeometryTests(unittest.TestCase):
    def test_fitted_image_bounds_and_coordinate_mapping(self):
        for height, width, rect in [
            (480, 640, (160, 0, 960, 720)),
            (600, 1600, (0, 120, 1280, 480)),
            (720, 1280, (0, 0, 1280, 720)),
        ]:
            image = np.full((height, width, 3), 123, np.uint8)
            self.assertEqual(analysis_rect(image.shape), rect)
            scaled = resize_frame(image)
            x, y, w, h = rect
            self.assertEqual(scaled.shape, (720, 1280, 3))
            self.assertTrue(np.all(scaled[y : y + h, x : x + w] == 123))
            self.assertEqual(np.count_nonzero(scaled), w * h * 3)

        src = np.zeros((480, 640, 3), np.uint8)
        mask = np.zeros((720, 1280), np.uint8)
        mask[0:8, 8:16] = 255
        mask[690:700, 1090:1100] = 255
        target = {"bbox": (1090, 690, 15, 15), "conf": 0.9}
        with patch("model.find_birds", side_effect=[[], [{**target, "bbox": (300, 300, 10, 10)}]]) as find:
            self.assertEqual(motion_roi_birds(None, False, src, mask, mask), [target])
            self.assertEqual(find.call_count, 2)
        with patch("model.find_birds", return_value=[{**target, "bbox": (620, 460, 10, 10)}]):
            self.assertEqual(tiled_birds(None, False, src), [target])


class DetectorComparisonTests(unittest.TestCase):
    @staticmethod
    def report(digest, rows):
        methods = ("full", "compact", "selective")
        report = dict(source_screened=True, sha256=digest * 64, sample_sha256="a" * 64,
                      partition_sha256="b" * 64, clips=len(rows), frames=100,
                      camera_groups=len(rows), confidence=0.25,
                      camera_counts={k: rows for k in methods})
        for k in methods:
            report[k] = dict(zip(("tp", "fp", "fn"), map(sum, zip(*rows))))
        return report

    def test_camera_pairing(self):
        a = self.report("1", [[2, 0, 6], [2, 2, 0], [0, 1, 0]])
        b = self.report("2", [[5, 1, 3], [1, 1, 1], [0, 3, 0]])
        gain = compare_detectors(a, b)["compact"]
        self.assertEqual(gain["recall_gain_pp"], 20)
        self.assertEqual(gain["extra_unmatched"], 2)
        self.assertEqual(gain["worsened_groups"], 1)
        self.assertEqual(gain["recall_gain_95pct_pp"], [-50, 37.5])
        for key, value in (("partition_sha256", "f" * 64), ("sample_sha256", "c" * 64),
                           ("source_screened", False), ("full", dict(tp=9, fp=5, fn=4))):
            with self.assertRaises(ValueError):
                compare_detectors(a, dict(b, **{key: value}))
        with self.assertRaises(ValueError):
            compare_detectors(a, self.report("2", list(reversed(b["camera_counts"]["full"]))))

    def test_sparse_support(self):
        for n in (0, 1):
            gain = compare_detectors(self.report("1", [[0, 3, n], [0, 1, 0]]),
                                     self.report("2", [[n, 0, 0], [0, 2, 0]]))["full"]
            self.assertIsNone(gain["recall_gain_95pct_pp"])
            self.assertEqual(gain["recall_gain_pp"], 100 if n else None)
            self.assertEqual(gain["extra_unmatched"], -2)


class CropTests(unittest.TestCase):
    def test_selective_replay_shares_predictions_and_counts_empty_frames(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            weights = folder / "mock.pt"
            weights.write_bytes(b"mock")
            (folder / "sample.mp4").touch()
            sources = folder / "sources.csv"
            sources.write_text("clip,split,camera,sha256\n"
                               f"other,train,a,{'1' * 64}\n"
                               f"sample,development,b,{hashlib.sha256(b'').hexdigest()}\n")
            mask = np.zeros((360, 960), np.uint8)
            mask[170:190, 150:170] = 255
            mask[170:189, 791:810] = 255
            windows = single_window(mask, second=True)
            x, y = windows[1][:2]
            for i in range(3):
                cv2.imwrite(str(folder / f"sample_{i}.png"), mask)
                (folder / f"sample_{i}.txt").write_text(
                    f"{x+10} {y+10} {x+20} {y+20}" if i == 0 else "")
            cap = Mock()
            cap.retrieve.return_value = True, np.zeros((*mask.shape, 3), np.uint8)
            hit = dict(bbox=(10, 10, 10, 10), conf=.9)
            with patch.object(cv2, "VideoCapture", return_value=cap), \
                 patch(__name__ + "._load_detector", return_value=(None, False)), \
                 patch(__name__ + ".find_birds", side_effect=[[], [], [hit]] * 2):
                result = replay_crops(folder, weights, stride=2, sources=sources,
                                      expected_sha=hashlib.sha256(b"mock").hexdigest())
            self.assertEqual(result["second_crop"]["by_camera"][0]["calls"], 2)
            self.assertEqual(result["second_crop"]["calls"], 2)
            self.assertEqual(result["second_crop"]["net_hits_per_100_calls"], 50)
            self.assertEqual(result["second_crop"]["extra_unmatched_per_100_calls"], 50)
            self.assertEqual(result["second_crop"]["transitions"]["newly_enclosed"]["recovered"], 1)
            self.assertEqual(result["compact"]["fn"], 1)
            self.assertEqual(result["selective"]["tp"], 1)
            self.assertEqual(result["selective_vs_compact"]["extra_unmatched"], 1)
            self.assertEqual(result["selective_vs_compact"]["recall_gain_pp"], 100)
            self.assertEqual(cap.grab.call_count, 3)
            cap.release.assert_called_once()


    def setUp(self):
        self.mask = np.zeros((720, 1280), np.uint8)

    def test_motion_windows_spacing_limits_and_native_merge(self):
        for x, size in [(310, 20), (355, 16), (392, 12), (1100, 5)]:
            self.mask[300 : 300 + size, x : x + size] = 255
        windows = motion_windows(self.mask, self.mask.shape)
        self.assertEqual(len(windows), 2)
        for x in (310, 355, 392, 1100):
            self.assertTrue(any(l <= x and r >= x + 5 and t <= 300 < b for l, t, r, b in windows))

        self.mask.fill(0)
        for y, x in [(0, 0), (0, 1270), (710, 0), (710, 1270)]:
            self.mask[y : y + 10, x : x + 10] = 255
        self.assertEqual(len(motion_windows(self.mask, self.mask.shape)), 3)

        self.mask.fill(0)
        self.mask[-10:, -10:] = 255
        source = np.zeros((1440, 2560, 3), np.uint8)
        full = {"bbox": (1270, 710, 8, 8), "conf": 0.5}
        crop = {"bbox": (300, 300, 16, 16), "conf": 0.9}
        with patch("model.find_birds", side_effect=[[full], [crop]]):
            self.assertEqual(motion_roi_birds(None, False, source, self.mask, self.mask), [{**full, "conf": 0.9}])


class PacedReplayTests(unittest.TestCase):
    def run_clock(self, policy, costs, grab_ms=0, retrieve_ms=0):
        now, events = 0.0, []
        cap = Mock()

        def advance(seconds):
            nonlocal now
            now += seconds

        cap.grab.side_effect = lambda: (events.append(now), advance(grab_ms / 1000.0), True)[2]
        cap.retrieve.side_effect = lambda: (advance(retrieve_ms / 1000.0), (True, len(events) - 1))[1]

        def process(image, index):
            self.assertEqual(index, image)
            advance(costs[index] / 1000.0)
            return image

        outputs, lag = paced_replay(cap, len(costs), 25, policy, process, clock=lambda: now, wait=advance)
        self.assertTrue(all(t >= i / 25.0 for i, t in enumerate(events)))
        return list(outputs), list(lag.values())

    def test_paced_policies_causality_and_video_export(self):
        frames, times = self.run_clock("latest", [105, 20, 20, 20, 20], 6, 3)
        self.assertEqual(frames, [0, 3, 4])
        np.testing.assert_allclose(times, [114, 35, 29])

        for policy in ("fifo", "alternate", "latest"):
            a, _ = self.run_clock(policy, [45, 56, 23, 20, 18])
            b, _ = self.run_clock(policy, [45, 56, 23, 240, 900])
            self.assertEqual([i for i in a if i <= 3], [i for i in b if i <= 3])

        with TemporaryDirectory() as tmp:
            path, weights = Path(tmp) / "bird.avi", Path(tmp) / "bird.pt"
            path.touch()
            weights.write_bytes(b"test")
            cap = Mock()
            image = np.zeros((100, 200, 3), np.uint8)
            cap.get.side_effect = lambda key: 25 if key == cv2.CAP_PROP_FPS else 6
            cap.read.return_value = (True, image)
            detector = Mock(names={0: "bird"})
            bird = {"bbox": (np.int64(20), 30, 10, 10), "conf": 0.9}

            def play(_src, count, fps, policy, process):
                self.assertEqual((count, fps, policy), (6, 25, "latest"))
                return {i: process(image, i) for i in range(6)}, {i: 50 * i for i in range(6)}

            with patch.dict(sys.modules, torch=Mock()), patch("cv2.VideoCapture", return_value=cap), \
                    patch("model.load_model", return_value=(detector, False)), \
                    patch("model.find_birds", return_value=[bird]), patch.object(sys.modules[__name__], "paced_replay", play):
                result = paced_video(path, weights)
                filtered = paced_video(path, weights, motion="auto", association="both-stages",
                                       early=True, confirm_two=True)
                self.assertEqual(filtered["confidence"], .05)
                self.assertEqual(filtered["timeline"][0]["tracks"], [])
                self.assertEqual(filtered["timeline"][2]["tracks"][0]["observations"], [0, 1, 2])
                self.assertAlmostEqual(filtered["timeline"][2]["tracks"][0]["remaining_ms"], 100)
            timeline = json.loads(json.dumps(result))["timeline"]
            self.assertEqual(result["processed"], 6)
            self.assertNotIn("forecast_xy", timeline[3]["tracks"][0])
            self.assertEqual(timeline[5]["tracks"][0]["remaining_ms"], -50.0)
            np.testing.assert_allclose(timeline[5]["tracks"][0]["forecast_xy"], (25.0, 35.0))

        with patch("model.load_model") as load:
            with self.assertRaises(ValueError):
                paced_video(Path("webcam"), Path("unused.pt"))
            load.assert_not_called()

    def test_origins_keep_unprocessed_frames(self):
        labels = {i: [("A", 4 * i, 0, 4 * i + 10, 10)] for i in range(15)}
        rows = []
        res = score_identities(labels, {8: [{"track_id": 1, "bbox": (32, 0, 10, 10), "conf": 0.9, "forecast": (57, 5)}]}, origins=rows)
        self.assertEqual((res["eligible"], res["supported"]), (2, 1))
        self.assertEqual(rows[0]["error"], 0.0)
        self.assertIsNone(rows[1]["error"])


class SchedulingTests(unittest.TestCase):
    def test_backlog_policies_and_validation(self):
        costs = {5: 120, 6: 60, 7: 80, 8: 60, 9: 40}
        self.assertEqual(schedule_frames(costs, 25), {5: 120, 6: 140, 7: 180, 8: 200, 9: 200})
        self.assertEqual(schedule_frames(costs, 25, "latest"), {5: 120, 8: 60, 9: 60})
        self.assertEqual(schedule_frames(costs, 25, "drop"), {5: 120, 8: 60})
        self.assertEqual(schedule_frames(costs, 25, "alternate"), {5: 120, 7: 120, 9: 80})
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                schedule_frames({0: bad}, 25)


class ProjectedEntryTests(unittest.TestCase):
    def test_disk_intersection_and_first_entry_interpolation(self):
        self.assertEqual(first_projected_entry([(0, 0), (2, 0)], (0, 0), 1), 0.0)
        self.assertEqual(first_projected_entry([(-2, 0), (-2, 0), (2, 0)], (0, 0), 1), 1.25)
        self.assertEqual(first_projected_entry([(-3, 1), (3, 1)], (0, 0), 1), 0.5)
        self.assertTrue(np.isinf(first_projected_entry([(3, 3), (4, 4)], (0, 0), 1)))

        paths = np.random.default_rng(415).normal(size=(150, 6, 2))
        hits = projected_hits(paths, (0.1, -0.3), 0.5)
        for path, hit in zip(paths, hits):
            t = first_projected_entry(path, (0.1, -0.3), 0.5)
            self.assertEqual(np.isfinite(t), hit)
            if hit and t > 0:
                j = min(4, int(t))
                p = path[j] + (t - j) * (path[j + 1] - path[j])
                self.assertAlmostEqual(np.linalg.norm(p - (0.1, -0.3)), 0.5)

    def test_forecast_window_and_residual_paths(self):
        tracker = ReplayAssociation("hybrid")
        for i in (0, 1, 4, 5, 7):
            bird = tracker.update([{"bbox": (3 * i, 4 * i, 20, 20), "conf": 0.8}], i, 25)[0]
        path, scale = forecast_window(tracker.tracks[1].history, 25)
        np.testing.assert_allclose(path[0], (31, 38))
        np.testing.assert_allclose(path[5], bird["forecast"])
        self.assertAlmostEqual(scale, np.hypot(4, 25 / 4))

        fit = np.zeros((6, 2))
        groups = {"many": [fit] * 19, "one": [fit + 10]}
        res = ResidualPaths(groups, held_out="new")
        self.assertAlmostEqual(res.probability(fit, 1, (0, 0), 2), 0.5)
        self.assertIsNone(res.multiplier)

        data = {i: np.zeros((2, 6, 2)) for i in range(9)}
        data[5][1, 2] = (6, 8)
        calibrated = ResidualPaths(data, held_out="new")
        self.assertEqual(calibrated.multiplier, 10)
        self.assertAlmostEqual(calibrated.probability(np.zeros((6, 2)), 2, (6, 8), 0.1), 1 / 18)


class WarningTests(unittest.TestCase):
    @staticmethod
    def rows(*states):
        return [
            {"frame": i + 1, "time_s": i, "curtailing": str(int(bool(s))), "threat_ids": s.replace("-", "")}
            for i, s in enumerate(states)
        ]

    def test_warning_duration_uses_timestamps_and_stops_at_end(self):
        rows = self.rows("1", "-", "", "2")
        for row, t in zip(rows, [0, 0.2, 3, 12]):
            row["time_s"] = t
        result = score(rows)
        self.assertEqual(result["false_starts"], 2)
        self.assertAlmostEqual(result["false_warning_fraction"], 0.25)
        self.assertIsNone(result["zero_start_poisson_upper_95_per_hour"])

    def test_zero_starts_need_exposure(self):
        key = "zero_start_poisson_upper_95_per_hour"
        self.assertIsNone(quiet_metrics(0, 0, 0)[key])
        rows = self.rows("", "")
        rows[-1]["time_s"] = 3600
        self.assertAlmostEqual(score(rows)[key], 2.995732, places=6)

    def test_review_batch_and_decimal_lead_thresholds(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cols = ["frame", "time_s", "curtailing", "threat_ids"]

            def write(name, states):
                with (folder / name).open("w", newline="") as s:
                    w = csv.DictWriter(s, fieldnames=cols)
                    w.writeheader()
                    w.writerows(self.rows(*states))

            write("quiet.csv", ["", "2", "-", "", "3", ""])
            write("early.csv", [""] * 10 + ["1"] + [""] * 10)
            write("late.csv", [""] * 18 + ["1", "", ""])
            write("miss.csv", [""] * 21)

            manifest = folder / "review.csv"
            header = "clip,site_day,log,kind,end_s,entry_s,track_id\n"
            body = "q,a,quiet.csv,quiet,5,,\ne,a,early.csv,entry,20,20,1\nl,b,late.csv,entry,20,20,1\nm,b,miss.csv,entry,20,20,\n"
            manifest.write_text(header + body)
            pooled = review_batch(manifest, 5)["pooled"]
            self.assertEqual((pooled["encounters"], pooled["misses"], pooled["late"], pooled["on_time"]), (3, 1, 1, 1))
            self.assertEqual(pooled["false_starts_per_hour"], 1440)
            self.assertAlmostEqual(pooled["false_warning_fraction"], 0.6)

            manifest.write_text("clip,site_day,log,kind,end_s,entry_s,track_id\na,station,run.csv,entry,16,15.2,1\n")
            for t, required, expected in ((15.1, 0.1, 1), (15.100001, 0.1, 0), (15.2, 1e-10, 0)):
                (folder / "run.csv").write_text(
                    f"frame,time_s,curtailing,threat_ids,process_ms\n1,0,0,,0\n2,{t},1,1,0\n3,16,0,,0\n"
                )
                res = review_batch(manifest, required)["pooled"]
                self.assertEqual((res["on_time"], res["serial_on_time"]), (expected, expected))

    def test_deadlines_separate_processing_from_queue_on_timed_subset(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = folder / "review.csv"
            lines = ["clip,site_day,log,kind,end_s,entry_s,track_id"]
            for i, (prior, cost) in enumerate([(0, 500), (0, 501), (15001, 500), (0, None)]):
                lines.append(f"{i},a,{i}.csv,entry,16,16,1")
                data = ["frame,time_s,curtailing,threat_ids", "1,0,0,", "2,15,1,1", "3,16,0,"]
                if cost is not None:
                    data = [f"{row},{ms}" for row, ms in zip(data, ("process_ms", prior, cost, 0))]
                (folder / f"{i}.csv").write_text("\n".join(data))
            manifest.write_text("\n".join(lines))
            result = review_batch(manifest, 0.5)["pooled"]
            self.assertEqual(result["on_time"], 4)
            self.assertIsNone(result["serial_on_time"])
            self.assertEqual(result["timed_deadlines"], dict(source_on_time=3, lost_to_processing=1,
                                                             lost_to_queue=1, delivered_on_time=1))

    def test_serial_backlog_and_warning_attribution(self):
        rows = self.rows("", "", "1", "", "")
        for row, cost in zip(rows, [1500, 1500, 250, 0, 0]):
            row["process_ms"] = cost
        res = score(rows, 4, 1)
        self.assertEqual((res["lead_seconds"], res["serial_lead_s"]), (2, 0.75))

        wrong = score(self.rows("2", "-", "", "1"), entry=3, track=1)
        self.assertTrue(wrong["missed"] and wrong["other_track_warned"])
        self.assertEqual(score(self.rows("", "2", "1;2", "1", "-"), entry=3.5, track=1)["lead_seconds"], 1.5)
        self.assertEqual(score(self.rows("", "1", "1;2", "-", "", "3", "-"))["false_starts"], 2)

        with self.assertRaises(ValueError):
            score(self.rows("", ""), entry=2, track=1)

    def test_suppress_overlapping_keeps_highest_confidence_non_overlapping(self):
        candidates = [
            {"bbox": (10, 10, 20, 20), "conf": 0.42},
            {"bbox": (11, 11, 20, 20), "conf": 0.91},
            {"bbox": (80, 80, 18, 18), "conf": 0.65},
        ]
        self.assertEqual([b["conf"] for b in suppress_overlapping(candidates)], [0.91, 0.65])


def dabois_photo(image: Path, weights: Path):
    """Still-photo mode. Use the conservative blend without video confirmation."""
    if not image.is_file():
        raise ValueError("Expected a local photo")
    frame = cv2.imread(str(image))
    if frame is None:
        raise ValueError("Cannot decode image")
    detector, _ = _load_detector(weights, single_only=True)
    birds = find_birds(detector, False, frame)
    return [dict(xywh=list(map(int, bird["bbox"])), confidence=bird["conf"])
            for bird in birds if bird["conf"] > .45]


def flight_columns(bird, width):
    """Optional human-readable direction and sampled image positions in video time."""
    path = bird.get("forecast_path")
    if "forecast" not in bird:
        return ["Waiting for more observations", "none"] + [""]*8
    x, y = model.bbox_center(bird["bbox"])
    u, v = bird["forecast"]
    dx, dy = u-x, v-y
    distance = math.hypot(dx, dy)
    if distance < 16*width/1280:
        direction = "Little movement expected"
    else:
        names = ("right", "down and right", "down", "down and left",
                 "left", "up and left", "up", "up and right")
        index = math.floor(math.atan2(dy, dx)*4/math.pi + .5) % 8
        direction = f"About {round(distance)} pixels {names[index]} in 0.20 seconds"
    if path is None:
        return [direction, "endpoint only"] + [""]*8
    return [direction, "five positions"] + [value for point in path[:-1] for value in point]


def feet_inches(meters):
    """Round once to a whole inch so the displayed remainder is never 12."""
    inches = math.floor(abs(meters) / .0254 + .5)
    feet, remainder = divmod(inches, 12)
    return f"{'-' if meters < 0 and inches else ''}{feet} ft {remainder} in"


SCALE_FIELDS = (
    "scale_status", "estimate_text", "assumed_size_cm", "known_depth_m", "focal_px", "span_px", "span_mad_fraction",
    "meters_per_px", "depth_m", "range_m", "range_ft_in", "plane_speed_mps", "plane_speed_mph",
    "plane_speed_ft_s", "forecast_net_m", "forecast_net_ft_in", "forecast_right_ft", "forecast_down_ft",
    "forecast_offsets_ft_in"
)


def scale_columns(camera, estimate):
    """Offsets are relative to the current center, with right and down positive."""
    row = dict(estimate, assumed_size_cm=camera.size_cm, known_depth_m=camera.depth_m,
               focal_px=camera.focal_px)
    if "range_m" in row:
        row["range_ft_in"] = feet_inches(row["range_m"])
    if "plane_speed_mps" in row:
        row["plane_speed_mph"] = row["plane_speed_mps"] / .44704
        row["plane_speed_ft_s"] = row["plane_speed_mps"] / .3048
    if "forecast_net_m" in row:
        row["forecast_net_ft_in"] = feet_inches(row["forecast_net_m"])
        row["forecast_right_ft"] = row["forecast_right_m"] / .3048
        row["forecast_down_ft"] = row["forecast_down_m"] / .3048
    if "offsets_m" in row:
        row["forecast_offsets_ft_in"] = json.dumps([
            [feet_inches(dx), feet_inches(dy)] for dx, dy in row["offsets_m"]])
    if "range_ft_in" in row:
        parts = ["Estimated range " + row["range_ft_in"]]
        if "plane_speed_mph" in row:
            parts.append(f"across view {row['plane_speed_mph']:.1f} mph")
        if "forecast_net_ft_in" in row:
            parts.append("predicted shift in 0.20 s " + row["forecast_net_ft_in"])
        row["estimate_text"] = ", ".join(parts)
    return [row.get(k) for k in SCALE_FIELDS]


def measure_log(source, output, camera):
    """Scale an existing DaboisV1 log without loading the detector or the video."""
    from itertools import groupby

    meter = model.FlightMeasurements(camera)
    with source.open(newline="") as src:
        reader = csv.DictReader(src)
        columns = reader.fieldnames or []
        required = {"frame", "video_s", "track_id", "x", "y", "width", "height", "forecast_x", "forecast_y"}
        if not required.issubset(columns) or set(SCALE_FIELDS).intersection(columns):
            raise ValueError("Expected an unscaled DaboisV1 video CSV")
        count = scaled = 0
        with output.open("x", newline="") as dest:
            writer = csv.writer(dest)
            writer.writerow(columns + list(SCALE_FIELDS))
            for _, group in groupby(reader, lambda r: r["frame"]):
                rows = list(group)
                birds = []
                for r in rows:
                    if not r["track_id"]:
                        continue
                    bird = dict(track_id=int(r["track_id"]), bbox=tuple(
                        float(r[k]) for k in ("x", "y", "width", "height")))
                    if r["forecast_x"] or r["forecast_y"]:
                        bird["forecast"] = float(r["forecast_x"]), float(r["forecast_y"])
                        if r.get("path_mode") == "five positions":
                            bird["forecast_path"] = [
                                tuple(float(r[f"forecast_{axis}_{ms}ms"]) for axis in "xy")
                                for ms in (40, 80, 120, 160)] + [bird["forecast"]]
                    birds.append(bird)
                if len({b["track_id"] for b in birds}) != len(birds) or len({r["video_s"] for r in rows}) != 1:
                    raise ValueError("Inconsistent frame group in input CSV")
                estimates = meter.measure(float(rows[0]["video_s"]), birds)
                scaled += sum("range_m" in item for item in estimates)
                count += len(birds)
                it = iter(estimates)
                for r in rows:
                    extra = scale_columns(camera, next(it)) if r["track_id"] else [""]*len(SCALE_FIELDS)
                    writer.writerow([r[k] for k in columns] + extra)
    return dict(boxes=count, scaled_boxes=scaled, focal_px=camera.focal_px)


def dabois_video(video: Path, weights: Path, output: Path, frames=None, *, flight_paths=False, scale_options=None):
    """Process a local constant-FPS file in order. Times are video time, not live deadlines."""
    if not video.is_file() or video.suffix.lower() not in (".mov", ".mp4", ".avi"):
        raise ValueError("Expected a local MP4, MOV, or AVI")
    if frames is not None and (type(frames) is not int or frames < 1):
        raise ValueError("Expected a positive frame limit")
    if output.exists():
        raise FileExistsError(output)
    detector, _ = _load_detector(weights, single_only=True)
    cap = cv2.VideoCapture(str(video.resolve()))
    durations = []
    seen = forecasts = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Unreadable video")
        companion = weights.with_name("dabois_flight.pt")
        flight = None
        if weights.name == "dabois_v1.pt" and companion.is_file():
            if hashlib.sha256(weights.read_bytes()).hexdigest() != (
                    "8592d82b44888f82877c9aa7cdb563aca01d1841566da303a2cac42ae11fd998"):
                raise ValueError("The flight model requires the matching daboisv1 detector")
            flight = model.DaboisFlight(companion)
        tracker = model.DaboisTracker(fps, frame.shape[1], flight=flight)
        shape = frame.shape
        camera = model.FlightScale.camera(shape[1], shape[0], **scale_options) if scale_options else None
        meter = model.FlightMeasurements(camera) if camera else None
        scaled = 0
        with output.open("x", newline="") as stream:
            log = csv.writer(stream)
            extra = []
            if flight_paths:
                extra = ["direction", "path_mode"] + [
                    f"forecast_{axis}_{ms}ms" for ms in (40, 80, 120, 160) for axis in "xy"]
            if meter:
                extra.extend(SCALE_FIELDS)
            log.writerow(["frame", "video_s", "processing_ms", "track_id", "source", "confidence",
                          "x", "y", "width", "height", "observations", "target_s", "forecast_x", "forecast_y"] + extra)
            while ok:
                if frame.shape != shape:
                    raise ValueError("Frame dimensions changed during replay")
                start = time.perf_counter()
                birds = tracker.process(detector, frame)
                elapsed = (time.perf_counter() - start) * 1000
                durations.append(elapsed)
                now = tracker.index / fps
                measurements = meter.measure(now, birds) if meter else None
                row = [tracker.index, now, elapsed]
                if not birds:
                    log.writerow(row + [""] * (11 + len(extra)))
                for j, bird in enumerate(birds):
                    seen += 1
                    fields = flight_columns(bird, shape[1]) if flight_paths else []
                    if meter:
                        fields += scale_columns(camera, measurements[j])
                        scaled += int("range_m" in measurements[j])
                    forecast = [""] * 4
                    if "forecast" in bird:
                        forecasts += 1
                        forecast = [json.dumps(bird["observations"]), now + tracker.lead_seconds,
                                    *bird["forecast"]]
                    log.writerow(row + [bird["track_id"], bird["source"], bird["conf"] or "",
                                        *bird["bbox"], *forecast] + fields)
                if frames is not None and len(durations) == frames:
                    break
                ok, frame = cap.read()
            if not ok and len(durations) < count:
                raise ValueError("Video ended early, CSV contains a partial replay")
    finally:
        cap.release()
    summary = dict(scaled_boxes=scaled, focal_px=camera.focal_px) if meter else {}
    return dict(frames=len(durations), fps=fps, boxes=seen, forecasts=forecasts, **summary,
                predictor="daboisv1-flight" if flight is not None else "optical-flow",
                p50_ms=float(np.median(durations)), p95_ms=float(np.percentile(durations, 95)))


class FlightMeasurementTests(unittest.TestCase):
    @staticmethod
    def moving(i, size=20, track=1, speed=100):
        cx = 500 + i*.04*speed
        return dict(track_id=track, bbox=(cx-size/2, 300-size/2, size, size),
                    forecast=(cx+16, 288), forecast_path=[(cx+3.2*k, 300-2.4*k) for k in range(1, 6)])

    def test_single_camera_distance_and_reference_agree(self):
        field = model.FlightScale.camera(1000, 600, size_cm=40, hfov_deg=90)
        measured = model.FlightScale.camera(1000, 600, size_cm=40, reference=(50, 5, 50))
        for cam in (field, measured):
            np.testing.assert_allclose(cam.position((500, 300), 20), (.02, 10, 10))
            self.assertAlmostEqual(cam.position((800, 300), 20)[2], math.hypot(10, 6))
            self.assertAlmostEqual(cam.position((500, 300), 10)[1], 20)

    def test_plane_speed_and_five_offsets(self):
        cam = model.FlightScale(1000, 600, 500, size_cm=40)
        meter = model.FlightMeasurements(cam)
        for i in range(6):
            bird = self.moving(i)
            before = json.dumps(bird)
            row, = meter.measure(i/25, [bird])
            self.assertEqual(json.dumps(bird), before)
        self.assertAlmostEqual(row["plane_speed_mps"], 2.)
        self.assertAlmostEqual(row["forecast_net_m"], .4)
        np.testing.assert_allclose(row["offsets_m"][-1], [.32, -.24])
        fields = dict(zip(SCALE_FIELDS, scale_columns(cam, row)))
        self.assertEqual(fields["forecast_net_ft_in"], "1 ft 4 in")
        self.assertEqual(fields["range_ft_in"], "32 ft 10 in")
        self.assertAlmostEqual(fields["plane_speed_mph"], 2/.44704)
        self.assertLess(fields["forecast_down_ft"], 0)
        self.assertEqual(len(json.loads(fields["forecast_offsets_ft_in"])), 5)

    def test_units_rounding_and_known_depth(self):
        self.assertEqual(feet_inches(11.9*.0254), "1 ft 0 in")
        self.assertEqual(feet_inches(-14*.0254), "-1 ft 2 in")
        self.assertEqual(feet_inches(-.001), "0 ft 0 in")
        cam = model.FlightScale(1000, 600, 500, depth_m=20)
        self.assertEqual(cam.position((500, 300), 10), cam.position((500, 300), 100))
        self.assertAlmostEqual(cam.position((500, 300), 100)[0], .04)

    def test_independent_tracks_outlier_and_gap(self):
        meter = model.FlightMeasurements(model.FlightScale(1000, 600, 500, size_cm=40))
        for i in range(6):
            a, b = meter.measure(i/25, [self.moving(i, size=90 if i == 2 else 20),
                                        self.moving(i, size=40, track=2, speed=0)])
        self.assertAlmostEqual(a["depth_m"], 10)
        self.assertAlmostEqual(b["depth_m"], 5)
        self.assertEqual(b["plane_speed_mps"], 0)
        self.assertIn("variable", a["scale_status"])
        self.assertEqual(meter.measure(.4, []), [])
        self.assertFalse(meter.histories)
        self.assertNotIn("range_m", meter.measure(.5, [self.moving(0)])[0])
        with self.assertRaises(ValueError):
            meter.measure(.5, [])

    def test_unsupported_sizes_and_clipping(self):
        meter = model.FlightMeasurements(model.FlightScale(1000, 600, 500, size_cm=40))
        for i, size in enumerate([10, 20, 40]):
            result, = meter.measure(i/25, [self.moving(i, size)])
        self.assertIn("unstable", result["scale_status"])
        for t, box in [(.12, (0, 50, 20, 20)), (.16, (30, 50, 7, 4))]:
            result, = meter.measure(t, [dict(track_id=1, bbox=box)])
            self.assertNotIn("range_m", result)
            self.assertFalse(meter.histories)

    def test_reject_invalid_calibration(self):
        for kw in [dict(), dict(size_cm=-2, hfov_deg=60), dict(size_cm=30, hfov_deg=180),
                   dict(size_cm=60, reference=(12, 2, 2000)), dict(size_cm=60, reference=(0, 2, 10)),
                   dict(size_cm=50, depth_m=20, hfov_deg=60), dict(size_cm=20, hfov_deg=60, reference=(1, 1, 1)),
                   dict(size_cm=60, hfov_deg=math.nan)]:
            with self.assertRaises(ValueError):
                model.FlightScale.camera(1000, 600, **kw)

    def test_existing_log_and_exclusive_output(self):
        with TemporaryDirectory() as tmp:
            source, dest = (Path(tmp)/name for name in ("source.csv", "measured.csv"))
            source.write_text("frame,video_s,track_id,x,y,width,height,forecast_x,forecast_y\n"
                              "0,0,,,,,,,\n1,0.04,1,490,290,20,20,,\n"
                              "2,0.08,1,494,290,20,20,,\n3,0.12,1,498,290,20,20,524,288\n")
            cam = model.FlightScale(1000, 600, 500, size_cm=40)
            self.assertEqual(measure_log(source, dest, cam)["scaled_boxes"], 1)
            with dest.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["scale_status"], "")
            self.assertEqual(rows[-1]["forecast_net_ft_in"], "1 ft 4 in")
            self.assertEqual(rows[-1]["forecast_offsets_ft_in"], "")
            saved = dest.read_bytes()
            with self.assertRaises(FileExistsError):
                measure_log(source, dest, cam)
            self.assertEqual(saved, dest.read_bytes())


class FlightTests(unittest.TestCase):
    """Exercise the video upgrade without importing torch or downloading any weights."""

    @staticmethod
    def engine():
        head = object.__new__(model.DaboisFlight)
        head.frames = model.deque(maxlen=8)
        head.blurred = model.deque(maxlen=8)
        head.centers = [np.zeros((5, 2, 20)), np.zeros((5, 2))] + [
            np.zeros((5, 2, 2)), np.zeros((5, 2))] * 2
        head.motion = [np.zeros((5, 2, 48)), *head.centers[1:]]
        return head

    @staticmethod
    def point(i, x, score=.8, size=20):
        ev = model._Evidence(score, .98, .95, .8, (size, size), (x, 80.), (0., 0.), (0., 0.))
        return model._Sighting(i, x, 80., size, score, evidence=ev)

    def test_reject_damaged_weights(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.pt"
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "weights"):
                model.DaboisFlight(path)

    def test_fit_uses_video_time_and_image_scale(self):
        head = self.engine()
        for fps, scale in [(25, 1.), (30, .5), (50, 1.5)]:
            points = [self.point(i, (100 + i*250/fps)*scale) for i in (0, 1, 3, 4)]
            x, y = head.predict(points, fps, scale, lambda *_: None)
            self.assertAlmostEqual(x, points[-1].x + 50*scale)
            self.assertAlmostEqual(y, 80.)

    def test_weak_boxes_cannot_start_tracks(self):
        head = self.engine()
        frame = np.zeros((180, 320), dtype=np.uint8)
        for i in range(10):
            self.assertEqual(head.candidates([dict(bbox=(10+i, 10, 8, 8), conf=.15)], frame, .25), [])
        self.assertEqual(len(head.frames), 8)
        self.assertEqual(head._regions(255-frame, .25), [])

    def test_temporal_confirmation_rejects_large_or_stationary_clutter(self):
        head = self.engine()
        head.frames.append(np.zeros((720, 1280), np.uint8))
        small = [self.point(i, 60+i*6, 0.) for i in range(4)]
        self.assertFalse(head.visible(small[:3], 25, 1.))
        self.assertTrue(head.visible(small, 25, 1.))
        for size, step in [(20, 0), (60, 15), (20, 45)]:
            points = [self.point(i, 60+i*step, 0., size) for i in range(5)]
            self.assertFalse(head.visible(points, 25, 1.))

    def test_registered_stop_slows_projection(self):
        head = self.engine()
        points = [self.point(i, 100+8*i) for i in range(4)]
        linear, _ = head.predict(points, 25, 1., lambda *_: None)
        slower, _ = head.predict(points, 25, 1., lambda *_: (-8., 0.))
        self.assertLess(slower, linear)
        self.assertGreaterEqual(slower, points[-1].x)

    def test_frame_gaps_clear_pixel_history(self):
        head = self.engine()
        tracker = model.DaboisTracker(25, 320, flight=head)
        with self.assertRaises(ValueError):
            tracker.update([], 0)
        for i in (0, 1, 4):
            tracker.update([], i, gray=np.zeros((180, 320), np.uint8))
        self.assertEqual(len(head.frames), 1)
        self.assertEqual(len(head.blurred), 1)


    def test_confirmation_resists_moving_clutter(self):
        from dataclasses import replace

        def clutter(i):
            p = self.point(i, 60 + i*7, 0.)
            return replace(p, evidence=replace(p.evidence, quality=.56, moving=.60))

        history = [clutter(i) for i in range(5)]
        # An old or absent confirmation cannot authorize a weak new track.
        self.assertFalse(model.DaboisFlight.confirmed(history, math.inf, 25))
        self.assertFalse(model.DaboisFlight.confirmed(history, 7, 25))
        self.assertTrue(model.DaboisFlight.confirmed(history, 6, 25))
        self.assertTrue(model.DaboisFlight.confirmed(history, 7, 30))

    def test_confirmed_tiny_flight_and_confident_start(self):
        points = [self.point(i, 60+i*7, 0.) for i in range(4)]
        confirm = model.DaboisFlight.confirmed
        self.assertFalse(confirm(points[:3], math.inf, 25))
        self.assertTrue(confirm(points, math.inf, 25))
        self.assertTrue(confirm([self.point(0, 60, .80)], math.inf, 25))

    def test_stationary_predictions_skip_visual_correction(self):
        from dataclasses import replace
        head = self.engine()
        head.residual = object()
        pixels = np.zeros((40, 40), np.uint8)
        points = [replace(self.point(i, 80), patch=pixels) for i in range(4)]
        with patch.object(head, "_visual_delta") as update:
            pred = head.predict(points, 25, 1., lambda *_: None)
        update.assert_not_called()
        np.testing.assert_allclose(pred, (80, 80))

    def test_visual_correction_uses_only_the_last_four_positions(self):
        from dataclasses import replace
        head = self.engine()
        head.residual = object()
        points = [replace(self.point(i, 80+12*i), patch=np.zeros((36, 36), np.uint8)) for i in range(4)]
        with patch.object(head, "_visual_delta", return_value=np.array([5., -5.])) as update:
            pred = head.predict(points, 25, 1., lambda *_: None)
        self.assertEqual([p.frame for p in update.call_args.args[0]], [0, 1, 2, 3])
        np.testing.assert_allclose(pred, (180., 76.))

    def test_trajectory_pixels_compare_fixed_locations(self):
        head = self.engine()
        for i in range(8):
            image = np.zeros((72, 112), np.uint8)
            image[34:38, 12+10*i:16+10*i] = 160
            head.frames.append(image)
        frames = [im.copy() for im in head.frames]
        stack = head._flight_patches(np.array([84., 36.]), np.array([10., 0.]), 14.)
        self.assertEqual(stack.shape, (16, 32, 32))
        self.assertTrue(np.isfinite(stack).all())
        self.assertTrue(np.all(stack[:, 14:18, 14:18].mean((1, 2)) > 1))
        for original, frame in zip(frames, head.frames):
            np.testing.assert_array_equal(original, frame)

    def test_trajectory_weight_and_video_scale(self):
        for scale in (1., .5):
            head = self.engine()
            head.frames.extend([np.zeros((160, 320), np.uint8)] * 8)
            head.trajectory = object()
            points = [self.point(i, (80+10*i)*scale, size=20*scale) for i in range(4)]
            target = np.array([152., 80./scale])
            with patch.object(head, "_trajectory_endpoint", return_value=target) as update:
                result = head.predict(points, 25, scale, lambda *_: None)
            update.assert_called_once()
            np.testing.assert_allclose(result, target*scale)

    def test_trajectory_requires_continuous_motion_and_history(self):
        for count, indices, step, fps in [(7, range(4), 12, 25), (8, (0, 2, 3, 4), 12, 25),
                                           (8, range(4), 1, 25), (8, range(4), 12, 60)]:
            head = self.engine()
            head.frames.extend([np.zeros((180, 320), np.uint8)] * count)
            points = [self.point(i, 80+i*step) for i in indices]
            original = head.predict(points, fps, 1., lambda *_: None)
            head.trajectory = object()
            with patch.object(head, "_trajectory_endpoint") as update:
                actual = head.predict(points, fps, 1., lambda *_: None)
            update.assert_not_called()
            self.assertEqual(actual, original)

    def test_forecast_partial_and_complete_exits(self):
        center = model.DaboisFlight._visible_center
        wh = np.array([20., 12.])
        bounds = np.array([320., 180.])
        for point, expected in [((120., 50.), (120., 50.)), ((-4., 80.), (3., 80.)),
                                ((320., 178.), (315., 176.)), ((332., 0.), (332., 0.))]:
            np.testing.assert_allclose(center(np.array(point), wh, bounds), expected)


    def test_waypoints_end_at_endpoint_and_use_all_five_times(self):
        head = self.engine()
        head.trajectory = object()
        head.frames.extend([np.zeros((240, 360), np.uint8)] * 8)
        points = [self.point(i, 80+14*i) for i in range(4)]
        path = np.array([[136., 80.], [150., 75.], [164., 71.], [178., 74.], [192., 80.]])

        def estimate(*args, estimates):
            estimates.extend([path, path])
            return path[-1]

        samples = []
        with patch.object(head, "_trajectory_endpoint", side_effect=estimate):
            end = head.predict(points, 25, 1., lambda *_: None, waypoints=samples)
        np.testing.assert_allclose(samples, path)
        self.assertEqual(samples[-1], end)

    def test_no_path_from_a_gap_or_stationary_target(self):
        head = self.engine()
        head.trajectory = object()
        head.frames.extend([np.zeros((240, 360), np.uint8)] * 8)
        for times, step in [([0, 1, 2, 3], 0), ([0, 1, 2, 4], 12)]:
            samples = []
            head.predict([self.point(i, 80+step*i) for i in times], 25, 1.,
                         lambda *_: None, waypoints=samples)
            self.assertEqual(samples, [])

    def test_path_join_preserves_endpoint_and_does_not_mutate_estimates(self):
        path = np.ones((5, 2))
        drift = np.zeros((5, 2))
        joined = model.DaboisFlight._join_path(path, drift, np.array([25.5, .5]))
        np.testing.assert_allclose(joined[:, 0], [1.5, 4.5, 9.5, 16.5, 25.5])
        np.testing.assert_allclose(path, 1.)
        np.testing.assert_allclose(drift, 0.)

    def test_flight_path_plain_language_and_missing_values(self):
        bird = dict(bbox=(20, 10, 20, 20))
        self.assertEqual(flight_columns(bird, 1280)[1:], ["none"] + [""]*8)
        bird["forecast"] = (70., -20.)
        cols = flight_columns(bird, 1280)
        self.assertIn("up and right", cols[0])
        self.assertEqual(cols[1:], ["endpoint only"] + [""]*8)
        bird["forecast_path"] = [(30+8*i, 20-8*i) for i in range(1, 6)]
        self.assertEqual(flight_columns(bird, 1280)[1:], ["five positions", 38, 12, 46, 4, 54, -4, 62, -12])
        self.assertEqual(flight_columns(dict(bbox=(0, 0, 2, 2), forecast=(6, 1)), 640)[0],
                         "Little movement expected")

    def test_flight_csv_optional_fields(self):
        with TemporaryDirectory() as tmp:
            video = Path(tmp)/"clip.mp4"
            video.touch()
            frame = np.zeros((80, 160, 3), np.uint8)
            cap = Mock()
            cap.get.side_effect = [25, 2]
            cap.read.side_effect = [(True, frame), (True, frame), (False, None)]
            bird = dict(bbox=(0, 0, 10, 10), track_id=1, conf=.8, source="detector",
                        observations=[0, 1, 2, 3], forecast=(55., 5.),
                        forecast_path=[(15.+10*i, 5.) for i in range(5)])
            output = Path(tmp)/"path.csv"
            with patch(__name__ + "._load_detector", return_value=(Mock(), False)), \
                    patch.object(cv2, "VideoCapture", return_value=cap), \
                    patch.object(model.DaboisTracker, "process", side_effect=[[], [bird]]):
                dabois_video(video, Path("test.pt"), output, flight_paths=True)
            with output.open() as stream:
                empty, found = list(csv.DictReader(stream))
            self.assertEqual((len(empty), len(found)), (24, 24))
            self.assertEqual(empty["path_mode"], "")
            self.assertEqual(found["path_mode"], "five positions")
            self.assertEqual(float(found["forecast_x_160ms"]), 45.)
            self.assertEqual(float(found["forecast_x"]), 55.)


class DaboisTests(unittest.TestCase):
    @staticmethod
    def bird(x, confidence=.8):
        return dict(bbox=(x - 10, 40, 20, 20), conf=confidence)

    def test_reject_single_weak_and_stationary_clutter(self):
        tracker = model.DaboisTracker(25)
        for i in range(10):
            self.assertEqual(tracker.update([self.bird(90, .35)], i), [])
        self.assertEqual(tracker.update([], 10), [])

    def test_fast_start_and_confirmation(self):
        tracker = model.DaboisTracker(25)
        self.assertEqual(tracker.update([self.bird(20, .49)], 0), [])
        self.assertEqual(tracker.update([self.bird(24, .24)], 1)[0]["track_id"], 1)
        self.assertEqual(tracker.update([self.bird(500)], 2)[0]["track_id"], 2)

    def test_crossing_order_and_forecast(self):
        tracker = model.DaboisTracker(25)
        for i in range(5):
            birds = [self.bird(100+20*i), self.bird(240-20*i)]
            out = tracker.update(birds[::-1] if i % 2 else birds, i)
        self.assertEqual([b["track_id"] for b in out], [1, 2])
        self.assertEqual([b["forecast"] for b in out], [(280, 50), (60, 50)])
        self.assertEqual(out[0]["observations"], [0, 1, 2, 3, 4])

    def test_motion_cannot_invent_or_perpetuate_bird(self):
        tracker = model.DaboisTracker(25)
        region = [(90, 40, 20, 20)]
        self.assertFalse(tracker.update([], 0, region))
        tracker.update([self.bird(100)], 1)
        self.assertFalse(tracker.update([], 2, region))
        tracker.update([self.bird(100)], 3)
        for i in range(4, 8):
            hit = tracker.update([], i, region)[0]
            self.assertEqual((hit["track_id"], hit["source"], hit["conf"]), (1, "motion", 0))
        self.assertFalse(tracker.update([], 8, region))
        self.assertEqual(tracker.update([self.bird(100)], 25)[0]["track_id"], 2)

    def test_gaps_and_fps(self):
        tracker = model.DaboisTracker(30)
        for i in (0, 2, 5):
            out = tracker.update([self.bird(50 + 2*i)], i)
        np.testing.assert_allclose(out[0]["forecast"], (72, 50), atol=1e-9)
        self.assertEqual(out[0]["observations"], [0, 2, 5])
        with self.assertRaises(ValueError):
            tracker.update([], 5)
        with self.assertRaises(ValueError):
            model.DaboisTracker(float("nan"))

    def test_camera_change_and_local_motion(self):
        tracker = model.DaboisTracker(25)
        frame = np.zeros((240, 320, 3), np.uint8)
        for _ in range(3):
            self.assertFalse(tracker.foreground(frame))
        frame[40:70, 90:115] = 255
        self.assertEqual(len(tracker.foreground(frame)), 1)
        self.assertFalse(tracker.foreground(np.full_like(frame, 255)))

    def test_photo_filter(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            cv2.imwrite(str(path), np.zeros((64, 64, 3), np.uint8))
            birds = [self.bird(24, .45), self.bird(30, .51)]
            with patch(__name__ + "._load_detector", return_value=(Mock(), False)), \
                    patch(__name__ + ".find_birds", return_value=birds):
                result = dabois_photo(path, Path("test.pt"))
            self.assertEqual(result, [dict(xywh=[20, 40, 20, 20], confidence=.51)])

    def test_fast_bird_and_partial_dropout(self):
        tracker = model.DaboisTracker(25)
        for i in range(3):
            birds = [dict(bbox=(120 * i, 50, 60, 25), conf=.8)]
            out = tracker.update(birds, i)
            self.assertEqual(out[0]["track_id"], 1)
        self.assertEqual(out[0]["forecast"], (870., 62.5))
        self.assertFalse(tracker.update([], 3, [(15, 10, 60, 25)]))
        self.assertFalse(tracker.update([], 4))

    def test_flow_tracks_texture_inside_wobbling_boxes(self):
        rng = np.random.default_rng(82)
        texture = rng.integers(0, 256, (65, 65), dtype=np.uint8)
        shifted = cv2.warpAffine(texture, np.float32([[1, 0, 2], [0, 1, -1]]), (65, 65))
        offset = model.DaboisTracker._flow_offset(texture, shifted)
        np.testing.assert_allclose(offset, (2, -1), atol=.35)
        self.assertIsNone(model.DaboisTracker._flow_offset(None, shifted))

    def test_flat_image_falls_back_to_center_velocity(self):
        flat = np.zeros((120, 200), dtype=np.uint8)
        tracker = model.DaboisTracker(25)
        for i in range(5):
            bird = tracker.update([self.bird(40 + i * 6)], i, gray=flat)[0]
        self.assertEqual(bird["forecast"], (94., 50.))
        self.assertEqual(bird["observations"], [0, 1, 2, 3, 4])

    def test_flow_changes_forecasts_only(self):
        frame = np.zeros((140, 200), dtype=np.uint8)
        plain, refined = model.DaboisTracker(25), model.DaboisTracker(25)
        with patch.object(model.DaboisTracker, "_flow_offset", return_value=(0., 0.)):
            for i in range(8):
                detections = [] if i == 5 else [self.bird(50 + i * 6), self.bird(160, .28)]
                old = plain.update(detections, i)
                new = refined.update(detections, i, gray=frame)
                for field in ["track_id", "bbox", "conf", "source", "horizon"]:
                    self.assertEqual([r.get(field) for r in old], [r.get(field) for r in new])
                self.assertEqual(["forecast" in r for r in old], ["forecast" in r for r in new])
                if i == 4:
                    self.assertEqual(new[0]["observations"], [1, 2, 3, 4])
                    self.assertAlmostEqual(new[0]["forecast"][0], 74 + 6 * .90 * 5)
                if i == 7:
                    self.assertEqual(new[0]["observations"], [3, 4, 6, 7])
                    self.assertAlmostEqual(new[0]["forecast"][0], 92 + 6 * .90 * 5)

    def test_flow_cannot_start_a_track(self):
        pixels = np.random.default_rng(42).integers(0, 256, (100, 200), dtype=np.uint8)
        tracker = model.DaboisTracker(25)
        with patch.object(model.DaboisTracker, "_flow_offset") as flow:
            for i in range(6):
                self.assertEqual(tracker.update([], i, [(20+i, 30, 25, 25)], gray=pixels), [])
            flow.assert_not_called()

    def test_fast_track_keeps_constant_speed(self):
        tracker = model.DaboisTracker(25)
        gray = np.zeros((140, 400), dtype=np.uint8)
        with patch.object(model.DaboisTracker, "_flow_offset", return_value=(0., 0.)):
            for i in range(5):
                bird = tracker.update([self.bird(50 + i * 35)], i, gray=gray)[0]
        self.assertEqual(bird["forecast"], (365., 50.))
        self.assertEqual(bird["observations"], [0, 1, 2, 3, 4])

    def test_dabois_csv_is_exclusive(self):
        with TemporaryDirectory() as folder:
            video = Path(folder) / "demo.mp4"
            video.touch()
            log = video.with_suffix(".csv")
            cap = Mock()
            cap.get.side_effect = [25, 4]
            frame = np.zeros((80, 160, 3), np.uint8)
            cap.read.side_effect = [(True, frame)] * 4 + [(False, None)]
            with patch(__name__ + "._load_detector", return_value=(Mock(), False)), \
                    patch.object(cv2, "VideoCapture", return_value=cap), \
                    patch.object(model, "find_birds", side_effect=[[], *[[self.bird(i)] for i in (20, 24, 28)]]):
                result = dabois_video(video, Path("test.pt"), log)
            self.assertEqual((result["frames"], result["forecasts"]), (4, 1))
            cap.release.assert_called_once()
            with log.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertFalse(rows[0]["track_id"])
            self.assertEqual(float(rows[-1]["forecast_x"]), 48)
            self.assertAlmostEqual(float(rows[-1]["target_s"]), .32)
            saved = log.read_bytes()
            with self.assertRaises(FileExistsError):
                dabois_video(video, Path("test.pt"), log)
            self.assertEqual(log.read_bytes(), saved)


def run_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--daboisv1-photo", "--dabois-photo", dest="dabois_photo", type=Path, help="daboisv1 conservative still-photo mode")
    mode.add_argument("--daboisv1", "--dabois", dest="dabois", type=Path, help="daboisv1 offline tracking, write to a new positional CSV")
    parser.add_argument("--flight-paths", action="store_true",
                        help="add plain-language direction and available 40–160 ms waypoints to the DaboisV1 CSV")
    mode.add_argument("--measure-log", type=Path, help="convert a saved DaboisV1 CSV without rerunning detection")
    parser.add_argument("--frame-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="original frame dimensions in pixels for --measure-log")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--bird-size-cm", type=float, help="assumed projected length of the longer box side")
    size.add_argument("--known-depth-m", type=float, help="fixed optical depth in meters instead of size inference")
    lens = parser.add_mutually_exclusive_group()
    lens.add_argument("--hfov-deg", type=float, help="horizontal field of view of the recorded frame")
    lens.add_argument("--reference", type=float, nargs=3, metavar=("WIDTH_CM", "DEPTH_M", "WIDTH_PX"),
                      help="calibrate focal length from a front-facing reference in the same camera setup")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("STOCK", "CANDIDATE"),
                      help="compare two source-screened crop JSON reports")
    mode.add_argument("--paced", type=Path, help="clocked replay of a constant-FPS local video")
    mode.add_argument("--crops", type=Path, help="folder of clip_frame.png masks and pixel xyxy .txt labels")
    mode.add_argument("--review", type=Path, help="CSV manifest of reviewed telemetry clips")
    mode.add_argument("--quiet", action="store_true", help="score a quiet telemetry CSV")
    mode.add_argument("--entry", type=float, help="first projected disk crossing timestamp (s)")
    parser.add_argument("--policy", choices=("fifo", "alternate", "latest"))
    parser.add_argument("--size", type=int, choices=(320, 512, 640, 832))
    parser.add_argument("--frames", type=int)
    parser.add_argument("--association", choices=PACED_MODES)
    parser.add_argument("--motion", choices=MOTION_MODES, default="linear5",
                        help="auto uses a three-point line through 0.2 s and decaying speed beyond")
    parser.add_argument("--horizon", type=int, default=5, help="forecast lead in video frames")
    parser.add_argument("--confirm-two", action="store_true", help="require hits on two adjacent source frames")
    parser.add_argument("--early", action="store_true", help="allow three-point forecasts after three observations")
    parser.add_argument("--track", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--sources", type=Path, help="development screening CSV: clip,split,camera,sha256")
    parser.add_argument("--weight-sha256", help="trusted digest for screened replay")
    parser.add_argument("--stride", type=int, help="sample every Nth labeled frame per clip")
    parser.add_argument("--required-lead", type=float)
    args = parser.parse_args()

    options = None
    if args.frame_size is not None and not args.measure_log:
        parser.error("--frame-size is only for --measure-log")
    if args.measure_log or any(v is not None for v in (args.bird_size_cm, args.known_depth_m,
                                                       args.hfov_deg, args.reference)):
        if not (args.dabois or args.measure_log) or not args.log:
            parser.error("Scaling requires --daboisv1 or --measure-log and a new output CSV")
        if args.bird_size_cm is None and args.known_depth_m is None:
            parser.error("Choose --bird-size-cm or --known-depth-m")
        if args.hfov_deg is None and args.reference is None:
            parser.error("Choose --hfov-deg or --reference")
        options = dict(size_cm=args.bird_size_cm, depth_m=args.known_depth_m,
                       hfov_deg=args.hfov_deg, reference=args.reference)
        if args.measure_log:
            if not args.frame_size or args.flight_paths:
                parser.error("--measure-log needs --frame-size WIDTH HEIGHT and uses the saved paths")
            camera = model.FlightScale.camera(*args.frame_size, **options)
            print(json.dumps(measure_log(args.measure_log, args.log, camera), indent=2))
            return
    if args.flight_paths and not args.dabois:
        parser.error("--flight-paths requires --daboisv1 VIDEO")
    if args.sources is not None or args.weight_sha256 is not None:
        if not (args.crops and args.weights and args.sources and args.weight_sha256):
            parser.error("Screening requires --crops --weights --sources --weight-sha256")
    if args.stride is not None and not (args.crops and args.weights and args.stride > 0):
        parser.error("--stride needs --crops and --weights and must be positive")
    if args.compare:
        if args.log or args.weights:
            parser.error("--compare takes only two JSON reports")
        try:
            result = compare_detectors(*(json.loads(p.read_text()) for p in args.compare))
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.dabois or args.dabois_photo:
        models = Path(__file__).resolve().parent / "models"
        if args.dabois_photo:
            if args.log or args.frames:
                parser.error("--dabois-photo emits JSON and accepts a single image")
            with contextlib.redirect_stdout(sys.stderr):
                result = dabois_photo(args.dabois_photo, args.weights or models / "dabois_photo.pt")
            print(json.dumps(result, indent=2, allow_nan=False))
            return
        if not args.log:
            parser.error("--dabois requires a new output CSV path")
        if (args.policy or args.size or args.association or args.confirm_two or args.early
                or args.motion != "linear5" or args.horizon != 5):
            parser.error("--dabois uses a fixed tracker and 0.20 second forecast")
        cv2.setNumThreads(0)
        with contextlib.redirect_stdout(sys.stderr):
            result = dabois_video(args.dabois, args.weights or models / "dabois_v1.pt", args.log, args.frames,
                                  flight_paths=args.flight_paths, scale_options=options)
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    if args.paced:
        if not args.weights:
            parser.error("--paced requires --weights")
        cv2.setNumThreads(0)
        with contextlib.redirect_stdout(sys.stderr):
            res = paced_video(
                args.paced, args.weights,
                policy=args.policy or "latest", size=args.size or 832,
                frames=125 if args.frames is None else args.frames,
                association=args.association or "hybrid", motion=args.motion, horizon=args.horizon,
                confirm_two=args.confirm_two, early=args.early,
            )
        print(json.dumps(res, allow_nan=False), flush=True)
        return

    if args.review:
        if args.required_lead is None:
            parser.error("--review requires --required-lead")
        print(json.dumps(review_batch(args.review, args.required_lead), indent=2))
        return

    if args.crops:
        with contextlib.redirect_stdout(sys.stderr):
            result = (replay_crops(args.crops, args.weights, args.stride or 1,
                                   sources=args.sources, expected_sha=args.weight_sha256)
                      if args.weights else compare_crops(args.crops))
        print(json.dumps(result, indent=2))
        return

    if not args.log:
        parser.error("Provide a telemetry CSV")
    with args.log.open(newline="") as stream:
        print(json.dumps(score(csv.DictReader(stream), args.entry, args.track), indent=2))



if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_cli()
    else:
        unittest.main()
