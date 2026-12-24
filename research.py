"""Offline video replay, trajectory uncertainty, and warning evaluation."""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import config
import model

PACED_MODES = ("hybrid", "overlap", "fast-start", "weak")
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
        if policy == "alternate" and index % 2:
            continue
        if policy == "latest" and index + 1 < count and clock() >= start + (index + 1) / fps:
            continue
        ok, image = cap.retrieve()
        if not ok or image is None:
            raise ValueError(f"Cannot decode offset {index}")
        outputs[index] = process(image, index)
        lag_ms[index] = (clock() - due) * 1000.0
    return outputs, lag_ms


def paced_tracker(association: str):
    if association == "fast-start":
        return ReplayAssociation("hybrid", start_radius=100)
    if association == "weak":
        return ReplayAssociation("hybrid", weak_floor=0.05)
    if association not in PACED_MODES:
        raise ValueError(f"Unknown association mode: {association}")
    return ReplayAssociation(association)


def paced_video(video: Path, weights: Path, *, policy: str = "latest", size: int = 832,
                frames: int = 125, association: str = "hybrid") -> dict:
    if not video.is_file() or video.suffix.lower() not in (".mp4", ".mov", ".avi"):
        raise ValueError("Expected a local MP4, MOV, or AVI file")
    if type(frames) is not int or frames < 1 or size not in (320, 512, 640, 832):
        raise ValueError("Expected a positive frame limit and supported detector size")

    tracker = paced_tracker(association)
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
                item["remaining_ms"] = 5000.0 / fps - lag[index]
            tracks.append(item)
        timeline.append({"frame": index, "lag_ms": lag[index], "tracks": tracks})

    return {
        "fps": fps, "width": first.shape[1], "height": first.shape[0],
        "frames": count, "processed": len(outputs), "policy": policy,
        "size": size, "forecast_frames": 5, "confidence": threshold,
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


def score(rows, entry: float = None, track: int = None) -> dict:
    if entry is None and track is not None:
        raise ValueError("Quiet clips cannot specify an entry track")
    if entry is not None and (not math.isfinite(entry) or entry <= 0):
        raise ValueError("Entry must be a positive timestamp")
    if track is not None and track < 1:
        raise ValueError("Track IDs start at 1")

    last = first = timed = delivered = None
    active = other = False
    starts, ready = 0, 0.0

    for number, row in enumerate(rows, 1):
        t = float(row["time_s"])
        if int(row["frame"]) != number or not math.isfinite(t):
            raise ValueError("Expected consecutive frames and finite timestamps")
        if (last is None and t != 0) or (last is not None and t <= last):
            raise ValueError("Video time must start at zero and strictly increase")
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
                first = t
                delivered = ready if timed else None
            other |= bool(ids - {track})

    if not last or (entry is not None and entry > last):
        raise ValueError("Telemetry does not cover the scored interval")
    if entry is None:
        return {"quiet_seconds": last, "false_starts": starts, "starts_per_hour": 3600.0 * starts / last}
    return {
        "missed": first is None,
        "lead_seconds": 0 if first is None else entry - first,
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
                "quiet_seconds": 0.0, "false_starts": 0, "encounters": 0,
                "misses": 0, "late": 0, "leads": [], "serial": [],
            })
            if row["kind"] == "quiet":
                if row["entry_s"] or row["track_id"]:
                    raise ValueError("Quiet clips cannot specify entry_s or track_id")
                res = score(entries)
                totals["quiet_seconds"] += res["quiet_seconds"]
                totals["false_starts"] += res["false_starts"]
            elif row["kind"] == "entry":
                entry = float(row["entry_s"])
                if entry < config.TTC_CRITICAL_S:
                    raise ValueError("Entry clip needs at least TTC_CRITICAL_S of prior video")
                res = score(entries, entry, int(row["track_id"]) if row["track_id"] else None)
                totals["encounters"] += 1
                if res["serial_lead_s"] is not None:
                    totals["serial"].append(res["serial_lead_s"])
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
        return {
            "serial_timed_encounters": len(serial),
            "serial_on_time": sum(_meets_lead(t, required_lead) for t in serial) if entries and len(serial) == entries else None,
            "quiet_hours": quiet / 3600.0, "false_starts": starts,
            "false_starts_per_hour": 3600.0 * starts / quiet if quiet else None,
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
    points = np.asarray(paths, dtype=float)
    hub = np.asarray(center, dtype=float)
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
    points = np.asarray(path, dtype=float)
    hub = np.asarray(center, dtype=float)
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
    residuals = points - (fit + times[:, None] * velocity)
    rms_sq = np.mean((residuals ** 2).sum(axis=1))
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
        hits = projected_hits(path + scale * self.errors, center, radius)
        return float(np.clip(self.weights @ hits, 0.0, 1.0))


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


def unmatched_labels(birds, boxes) -> set:
    remaining = {i: (x, y, u - x, v - y) for i, (x, y, u, v) in enumerate(boxes)}
    for bird in sorted(birds, key=lambda b: -b["conf"]):
        if not remaining:
            break
        best = max(remaining, key=lambda i: model.compute_iou(bird["bbox"], remaining[i]))
        if model.compute_iou(bird["bbox"], remaining[best]) >= 0.5:
            del remaining[best]
    return set(remaining)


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
        fill = (cv2.contourArea(contour) + 1) / (w * h)
        rank = fill * min(w, h) / max(w, h) * min(32.0, math.sqrt(w * h))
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
    delta = counts[:, 0] - base[:, 0]
    fp_delta = counts[:, 1] - base[:, 1]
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


def replay_detector(folder: Path, weights: Path, stride: int = 1) -> dict:
    if stride < 1:
        raise ValueError("Expected a positive stride")
    detector, coco = _load_detector(weights)

    def detect(image):
        return model.find_birds(detector, coco, image)

    keys = ("full", "motion", "grid", "largest", "compact", "selective")
    totals = {k: np.zeros(5, dtype=int) for k in keys}
    by_size, breakdown = {k: {} for k in keys}, {k: {} for k in keys}
    times, calls = {k: [] for k in keys}, {k: 0 for k in keys}
    frames = 0

    clips = {}
    for clip, index, mask, boxes in annotations(folder, stride):
        clips.setdefault(clip, []).append((index, mask, boxes))
    if not clips:
        raise ValueError("No sampled frames")

    clip_results = []
    for offset, (clip, samples) in enumerate(sorted(clips.items())):
        path = folder / f"{clip}.mp4"
        if not path.is_file():
            raise FileNotFoundError(path)
        cap = cv2.VideoCapture(str(path.resolve()))
        pos, per_clip = -1, {k: np.zeros(3, dtype=int) for k in keys}
        try:
            for index, mask, boxes in sorted(samples, key=lambda item: item[0]):
                while pos < index:
                    if not cap.grab():
                        raise ValueError("Video ended before annotated frame")
                    pos += 1
                ok, image = cap.retrieve()
                if not ok or image.shape[:2] != mask.shape:
                    raise ValueError("Frame and mask dimensions do not match")
                if frames == 0:
                    detect(image)

                selective = single_window(mask, second=True)
                start = time.perf_counter()
                full = detect(image)
                full_ms = 1000.0 * (time.perf_counter() - start)
                times["full"].append(full_ms)

                filtered = model.suppress_overlapping(full)
                baseline = unmatched_labels(filtered, boxes)
                hits = len(boxes) - len(baseline)
                counts = (hits, len(filtered) - hits, len(baseline))
                totals["full"][:3] += counts
                per_clip["full"] += counts

                windows = model.motion_windows(mask, image.shape)
                methods = [
                    ("motion", windows),
                    ("grid", list(grid_windows(windows, image.shape, index + offset))),
                    ("largest", windows[:1]),
                    ("compact", selective[:1]),
                    ("selective", selective),
                ]
                if frames % 2:
                    methods.reverse()

                for key, crops in methods:
                    calls[key] += len(crops)
                    start = time.perf_counter()
                    birds = crop_predictions(image, full, crops, detect)
                    times[key].append(full_ms + 1000.0 * (time.perf_counter() - start))
                    res = match_boxes(birds, boxes, crops, by_size[key], baseline=baseline, breakdown=breakdown[key])
                    totals[key] += res
                    per_clip[key] += res[:3]
                frames += 1
        finally:
            cap.release()
        clip_results.append(per_clip)

    result = {
        "clips": len(clips), "frames": frames, "stride": stride,
        "extra_calls_per_method": calls["motion"],
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    for key, (tp, fp, fn, inside, missed) in totals.items():
        result[key] = {
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "extra_calls": calls[key],
            "median_ms": float(np.median(times[key])), "p95_ms": float(np.percentile(times[key], 95)),
        }
        if key != "full":
            result[key].update({
                "full_vs_merged": breakdown[key], "enclosed_by_size": by_size[key],
                "enclosed": int(inside), "missed_enclosed": int(missed),
                "missed_not_enclosed": int(fn - missed),
            })
    result["selective_vs_compact"] = paired_clip_gain(clip_results, "selective", "compact")
    return result


class ReplayAssociation:
    def __init__(self, mode: str = "hybrid", *, max_span_frames: int = 8, weak_floor=None, start_radius=None):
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
        self.last_strong = {}
        self.tracks = {}
        self.next_id = 1

    def update(self, birds: list, index: int, fps: float) -> list:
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
                        limit = 10 + (360 if len(previous[i].history) == 1 else 180) * elapsed
                        costs[i][j] = dist / limit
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
                    if current and (
                        len(current.history) > 1 or len(track.history) < 2
                        or now - current.history[-1][0] <= 2 / fps + 1e-9
                    ):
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
            recent = [
                t for t in previous
                if t not in used and len(t.history) >= 2 and index - self.last_strong[t.number] <= 2
            ]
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
            center = model.bbox_center(bird["bbox"])
            if self.weak_floor is not None and bird["conf"] > config.DETECTOR_CONFIDENCE:
                self.last_strong[track.number] = index
            track.history.append((now, center))
            track.target = bird
            output = {**bird, "track_id": track.number}
            if len(track.history) == 5 and now - track.history[0][0] <= self.max_span_frames / fps + 1e-9:
                times = np.array([t for t, _ in track.history]) - now
                fit, velocity = _linear_fit(times, np.array([p for _, p in track.history]))
                output["forecast"] = fit + 5.0 / fps * velocity
            visible.append(output)
        return visible


def score_identities(labels: dict, outputs: dict, *, history_frames: int = 8, origins: list = None) -> dict:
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
    errors, last, previous = [], {}, None
    for index, boxes in sorted(truth.items()):
        if previous is None or index != previous + 1:
            last.clear()
        previous = index
        last = {k: v for k, v in last.items() if k in boxes}
        birds = outputs.get(index, [])
        if len({b["track_id"] for b in birds}) != len(birds):
            raise ValueError("Duplicate track_id in single frame")

        remaining, assigned = boxes.copy(), {}
        for bird in sorted(birds, key=lambda b: -b["conf"]):
            overlaps = {k: model.compute_iou(bird["bbox"], box) for k, box in remaining.items()}
            if overlaps and max(overlaps.values()) >= 0.5:
                key = max(overlaps, key=overlaps.get)
                assigned[key] = bird
                del remaining[key]
            elif "forecast" in bird:
                unmatched += 1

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
            if not all(key in truth.get(t, {}) for t in range(index - history_frames, index + 6)):
                continue
            eligible += 1
            bird = assigned.get(key, {})
            target = model.bbox_center(truth[index + 5][key])
            error = None
            if "forecast" in bird:
                error = math.dist(bird["forecast"], target)
                errors.append(error)
            if origins is not None:
                origins.append({
                    "frame": index, "identity": key, "side": max(box[2:]),
                    "displacement": math.dist(model.bbox_center(box), target),
                    "error": error,
                    "stationary_error": None if error is None else math.dist(model.bbox_center(bird["bbox"]), target),
                })

    return {
        "matched": matched, "transitions": transitions, "switches": switches,
        "gaps": gaps, "fragments": fragments, "post_gap_matches": fragments,
        "same_id_recoveries": recoveries, "eligible": eligible, "supported": len(errors),
        "unmatched_forecast_boxes": unmatched, "errors": errors,
    }


def annotations(folder: Path, stride: int = 1):
    indices, seen = {}, set()
    for path in sorted(folder.glob("*.png")):
        clip, _, frame = path.stem.rpartition("_")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--paced", type=Path, help="clocked replay of a constant-FPS local video")
    mode.add_argument("--crops", type=Path, help="folder of clip_frame.png masks and pixel xyxy .txt labels")
    mode.add_argument("--review", type=Path, help="CSV manifest of reviewed telemetry clips")
    mode.add_argument("--quiet", action="store_true", help="score a quiet telemetry CSV")
    mode.add_argument("--entry", type=float, help="first projected disk crossing timestamp (s)")
    parser.add_argument("--policy", choices=("fifo", "alternate", "latest"))
    parser.add_argument("--size", type=int, choices=(320, 512, 640, 832))
    parser.add_argument("--frames", type=int)
    parser.add_argument("--render", type=Path)
    parser.add_argument("--association", choices=PACED_MODES)
    parser.add_argument("--track", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--required-lead", type=float)
    args = parser.parse_args()

    optional = {
        "log", "policy", "size", "frames", "render", "association",
        "track", "weights", "stride", "confidence", "required_lead",
    }
    used = {k for k in optional if getattr(args, k) not in (None, False)}

    def allow_only(allowed: set, message: str):
        if not used <= allowed:
            parser.error(message)

    if args.paced:
        allow_only({"weights", "policy", "size", "frames", "association", "render"},
                   "--paced accepts --weights, --policy, --size, --frames, --association, --render")
        if not args.weights:
            parser.error("--paced requires --weights")
        if args.render and (args.render.suffix.lower() != ".mp4" or args.render.exists() or not args.render.parent.is_dir()):
            parser.error("--render requires a new .mp4 path in an existing directory")
        cv2.setNumThreads(1)
        with contextlib.redirect_stdout(sys.stderr):
            res = paced_video(
                args.paced, args.weights,
                policy=args.policy or "latest",
                size=args.size or 832,
                frames=125 if args.frames is None else args.frames,
                association=args.association or "hybrid",
            )
        print(json.dumps(res, allow_nan=False), flush=True)
        if args.render:
            from frontend import render_paced
            render_paced(args.paced, res, args.render)
        return

    if args.review:
        allow_only({"required_lead"}, "--review accepts only --required-lead")
        if args.required_lead is None:
            parser.error("--review requires --required-lead")
        print(json.dumps(review_batch(args.review, args.required_lead), indent=2))
        return

    if args.crops:
        if args.weights:
            allow_only({"weights", "stride", "confidence"}, "Unsupported option with --crops --weights")
            if args.confidence is not None:
                if not 0 < args.confidence < 1:
                    parser.error("--confidence must be between 0 and 1")
                config.CONFIDENCE_THRESHOLD = config.DETECTOR_CONFIDENCE = args.confidence
            res = replay_detector(args.crops, args.weights, 1 if args.stride is None else args.stride)
            if args.confidence is not None:
                res["confidence"] = args.confidence
        else:
            allow_only(set(), "--crops without --weights takes no extra flags")
            res = compare_crops(args.crops)
        print(json.dumps(res, indent=2))
        return

    allow_only({"log", "track"}, "Telemetry scoring accepts only a CSV log and optional --track")
    if not args.log:
        parser.error("Provide a telemetry CSV")
    with args.log.open(newline="") as stream:
        print(json.dumps(score(csv.DictReader(stream), args.entry, args.track), indent=2))


if __name__ == "__main__":
    main()
