"""Replay local bird videos, compare forecasts and score reviewed warnings."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

from config import TTC_CRITICAL_S


def paced_replay(cap, count, fps, policy, process, *, clock=time.perf_counter, wait=time.sleep):
    """Play a contiguous, constant-rate excerpt against a monotonic clock.

    Position cap at the first frame before calling. process(image, offset)
    must finish synchronously. Offsets and deadlines use the original cadence
    even when frames are skipped. Never read ahead of a nominal arrival.
    """
    if type(count) is not int or count <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive frame count and FPS")
    if policy not in ("fifo", "alternate", "latest"):
        raise ValueError("Unknown paced replay policy")
    outputs, lag_ms = {}, {}
    start = clock()
    for index in range(count):
        due = start + index/fps
        while clock() < due:
            wait(max(0., due-clock()))
        if not cap.grab():
            raise ValueError(f"Video ended at offset {index}")
        if policy == "alternate" and index % 2:
            continue
        if policy == "latest" and index+1 < count and clock() >= start + (index+1)/fps:
            continue
        ok, image = cap.retrieve()
        if not ok or image is None:
            raise ValueError(f"Cannot decode offset {index}")
        outputs[index] = process(image, index)
        lag_ms[index] = (clock()-due)*1000
    return outputs, lag_ms


PACED_MODES = ("hybrid", "overlap", "fast-start", "weak")


def paced_tracker(association):
    """Fixed experimental settings for offline replay only."""
    if association == "fast-start":
        return ReplayAssociation("hybrid", start_radius=100)
    if association == "weak":
        return ReplayAssociation("hybrid", weak_floor=.05)
    if association not in PACED_MODES:
        raise ValueError("Unknown paced association")
    return ReplayAssociation(association)


def paced_video(video, weights, *, policy="latest", size=832, frames=125, association="hybrid"):
    """Headless local replay. Emit native coordinates and actual delivery lag."""
    import hashlib
    import cv2
    import config
    from model import load_model, find_birds

    if not video.is_file() or video.suffix.lower() not in (".mp4", ".mov", ".avi"):
        raise ValueError("Use a local constant-frame-rate MP4, MOV or AVI")
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        raise ValueError("Use trusted local .pt weights")
    if type(frames) is not int or frames < 1 or size not in (320, 512, 640, 832):
        raise ValueError("Expected a positive frame limit and supported detector size")
    tracker = paced_tracker(association)
    import torch
    model, coco = load_model(str(weights.resolve()))
    if coco or model.names != {0: "bird"}:
        raise ValueError("Paced replay needs a single-class bird detector")
    model.add_callback("on_predict_start", lambda _: torch.set_num_threads(3))
    threshold = tracker.weak_floor or config.DETECTOR_CONFIDENCE

    def process(image, index):
        birds = find_birds(model, False, image, pilot_size=size, pilot_confidence=threshold)
        merged = crop_predictions(image, birds, [], None)
        return tracker.update(merged, index, fps)

    cap = cv2.VideoCapture(str(video.resolve()))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = min(frames, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        ok, first = cap.read()
        if not ok or count < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read video or determine its constant frame rate")
        find_birds(model, False, first, pilot_size=size, pilot_confidence=threshold)
        # Reopen instead of relying on approximate keyframe seeking.
        cap.release()
        cap = cv2.VideoCapture(str(video.resolve()))
        outputs, lag = paced_replay(cap, count, fps, policy, process)
    finally:
        cap.release()
    timeline = []
    for index, birds in outputs.items():
        tracks = []
        for bird in birds:
            track = dict(id=bird["track_id"], xywh=list(map(int, bird["bbox"])),
                         confidence=bird["conf"])
            if "forecast" in bird:
                track["forecast_xy"] = bird["forecast"].tolist()
                track["remaining_ms"] = 5000/fps-lag[index]
            tracks.append(track)
        timeline.append(dict(frame=index, lag_ms=lag[index], tracks=tracks))
    return dict(fps=fps, width=first.shape[1], height=first.shape[0], frames=count,
                processed=len(outputs), policy=policy, size=size, forecast_frames=5,
                confidence=threshold, association=association,
                new_track_confidence=config.DETECTOR_CONFIDENCE, start_radius_px=tracker.start_radius,
                weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                timeline=timeline)


def schedule_frames(cost_ms, fps, policy="fifo"):
    """Return processed frame indices and capture-to-completion lag in ms.

    Single worker, one clip. Latest retains one pending frame and replaces it
    at each arrival. Drop discards all arrivals during processing. Costs are
    recorded offline and never influence which pending frame is selected.
    """
    if not math.isfinite(fps) or fps <= 0 or policy not in ("fifo", "drop", "latest", "alternate"):
        raise ValueError("Expected a positive FPS and a known queue policy")
    frames = sorted(cost_ms)
    if any(not isinstance(i, int) or i < 0 or not math.isfinite(cost_ms[i]) or cost_ms[i] < 0
           for i in frames):
        raise ValueError("Expected nonnegative integer frames and finite nonnegative costs")
    result = {}
    ready = 0.
    pos = 0
    while pos < len(frames):
        if policy == "latest":
            while pos+1 < len(frames) and 1000*frames[pos+1]/fps <= ready:
                pos += 1
        index = frames[pos]
        pos += 1
        release = 1000*index/fps
        if policy == "drop" and release < ready:
            continue
        if policy == "alternate" and (index-frames[0]) % 2:
            continue
        ready = max(ready, release)+cost_ms[index]
        result[index] = ready-release
    return result


def _meets_lead(seconds, minimum):
    """Compare positive leads with an absolute tolerance for timestamp subtraction."""
    return seconds > 0 and (seconds >= minimum or
                            math.isclose(seconds, minimum, rel_tol=0, abs_tol=1e-9))


def score(rows, entry=None, track=None):
    """Use video time, not wall time. Track must be verified for this run."""
    if entry is None and track is not None:
        raise ValueError("A quiet clip cannot have an entry track")
    if entry is not None and (not math.isfinite(entry) or entry <= 0):
        raise ValueError("Entry must be a positive video timestamp")
    if track is not None and track < 1:
        raise ValueError("Track IDs start at 1")

    last = None
    active = False
    starts = 0
    first = None
    other = False
    ready = 0.
    timed = None
    delivered = None
    for number, row in enumerate(rows, 1):
        t = float(row["time_s"])
        if int(row["frame"]) != number or not math.isfinite(t):
            raise ValueError("Expected consecutive frames and finite timestamps")
        if (last is None and t != 0) or (last is not None and t <= last):
            raise ValueError("Video time must start at zero and increase")
        last = t
        has_time = "process_ms" in row
        if timed is not None and timed != has_time:
            raise ValueError("Incomplete processing times")
        timed = has_time
        if timed:
            cost = float(row["process_ms"])
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Invalid processing time")
            # Serial replay, one worker, no dropped frames or decoder overhead.
            ready = max(t, ready) + cost/1000
        if row["curtailing"] not in ("0", "1"):
            raise ValueError("Expected binary curtailing state")
        on = row["curtailing"] == "1"
        starts += int(on and not active)
        active = on
        ids = {int(i) for i in row["threat_ids"].split(";") if i}
        if ids and not on:
            raise ValueError("Threats must trigger the simulated slowdown")
        if entry is not None and t < entry and _meets_lead(TTC_CRITICAL_S, entry-t):
            if first is None and track in ids:
                first = t
                delivered = ready if timed else None
            other |= bool(ids - {track})

    if not last or (entry is not None and entry > last):
        raise ValueError("Need a complete clip covering the reviewed interval")
    if entry is None:
        return dict(quiet_seconds=last, false_starts=starts, starts_per_hour=3600*starts/last)
    return dict(missed=first is None, lead_seconds=0 if first is None else entry-first,
                serial_lead_s=(max(0., entry-delivered) if delivered is not None
                               else 0. if timed else None),
                other_track_warned=other, available_history_seconds=min(entry, TTC_CRITICAL_S))



def review_batch(manifest, required_lead):
    """Aggregate reviewed, non-overlapping offline clips, never unreviewed detections."""
    import hashlib

    if not math.isfinite(required_lead) or not 0 < required_lead <= TTC_CRITICAL_S:
        raise ValueError("Required lead must be within the forecast horizon")
    seen, hashes = set(), set()
    groups = {}
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            clip, group = row["clip"].strip(), row["site_day"].strip()
            if not clip or not group or clip in seen:
                raise ValueError("Expected unique clip IDs and site/day groups")
            seen.add(clip)
            path = manifest.parent / row["log"]
            data = path.read_bytes()
            digest = hashlib.sha256(data).digest()
            if digest in hashes:
                raise ValueError("Duplicate telemetry")
            hashes.add(digest)
            entries = list(csv.DictReader(data.decode("utf-8").splitlines()))
            end = float(row["end_s"])
            if not entries or not math.isfinite(end) or abs(float(entries[-1]["time_s"])-end) > .001:
                raise ValueError("Telemetry must cover the reviewed interval")
            totals = groups.setdefault(group, dict(quiet_seconds=0., false_starts=0,
                                                   encounters=0, misses=0, late=0, leads=[], serial=[]))
            if row["kind"] == "quiet":
                if row["entry_s"] or row["track_id"]:
                    raise ValueError("Quiet clips cannot have encounter labels")
                result = score(entries)
                totals["quiet_seconds"] += result["quiet_seconds"]
                totals["false_starts"] += result["false_starts"]
            elif row["kind"] == "entry":
                entry = float(row["entry_s"])
                if entry < TTC_CRITICAL_S:
                    raise ValueError("Need a full forecast window before entry")
                track = int(row["track_id"]) if row["track_id"] else None
                result = score(entries, entry, track)
                totals["encounters"] += 1
                if result["serial_lead_s"] is not None:
                    totals["serial"].append(result["serial_lead_s"])
                if result["missed"]:
                    totals["misses"] += 1
                else:
                    lead = result["lead_seconds"]
                    totals["leads"].append(lead)
                    totals["late"] += int(not _meets_lead(lead, required_lead))
            else:
                raise ValueError("Expected quiet or entry")
    if not groups:
        raise ValueError("Empty review manifest")

    def summarize(values):
        from statistics import median
        quiet = sum(v["quiet_seconds"] for v in values)
        starts = sum(v["false_starts"] for v in values)
        entries = sum(v["encounters"] for v in values)
        misses = sum(v["misses"] for v in values)
        late = sum(v["late"] for v in values)
        leads = [lead for v in values for lead in v["leads"]]
        serial = [lead for v in values for lead in v["serial"]]
        return dict(serial_timed_encounters=len(serial),
                    serial_on_time=(sum(_meets_lead(t, required_lead) for t in serial)
                                    if entries and len(serial) == entries else None),
                    quiet_hours=quiet/3600, false_starts=starts,
                    false_starts_per_hour=3600*starts/quiet if quiet else None,
                    encounters=entries, misses=misses, late=late,
                    on_time=entries-misses-late,
                    on_time_fraction=(entries-misses-late)/entries if entries else None,
                    median_detected_lead_s=median(leads) if leads else None)
    return dict(required_lead_s=required_lead, clips=len(seen),
                pooled=summarize(list(groups.values())),
                site_days={group: summarize([v]) for group, v in groups.items()})


def projected_hits(paths, center, radius):
    """Any line segment touching a 2D disk, including initial occupancy."""
    import numpy as np

    points = np.asarray(paths, dtype=float)
    hub = np.asarray(center, dtype=float)
    if (points.ndim != 3 or points.shape[1] < 2 or points.shape[2] != 2
            or hub.shape != (2,) or not np.isfinite(points).all()
            or not np.isfinite(hub).all() or not math.isfinite(radius) or radius <= 0):
        raise ValueError("Expected finite paths, center and positive radius")
    start = points[:, :-1]-hub
    step = np.diff(points, axis=1)
    squared = (step*step).sum(axis=2)
    fraction = np.divide(-(start*step).sum(axis=2), squared,
                         out=np.zeros_like(squared), where=squared > 0)
    closest = start+np.clip(fraction, 0, 1)[:, :, None]*step
    return ((closest*closest).sum(axis=2) <= radius**2).any(axis=1)


def first_projected_entry(path, center, radius):
    """First contact in fractional frame periods, or infinity for a miss."""
    import numpy as np

    points = np.asarray(path, dtype=float)
    hub = np.asarray(center, dtype=float)
    if not projected_hits(points[None], hub, radius)[0]:
        return math.inf
    offsets = points-hub
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        c = start@start-radius*radius
        if c <= 0:
            return float(i)
        step = end-start
        a = step@step
        b = start@step
        if a == 0 or b >= 0:
            continue
        # Check the finite segment before clamping roundoff at a tangent.
        nearest = start+min(1., -b/a)*step
        if nearest@nearest <= radius*radius:
            # Equivalent to the smaller quadratic root without cancellation.
            return i+min(1., float(c/(-b+math.sqrt(max(0., b*b-a*c)))))
    return math.inf


def _linear_fit(times, points):
    """Position at time zero and slope, using actual observation times."""
    centered = times-times.mean()
    velocity = centered@points/(centered@centered)
    return points.mean(axis=0)-times.mean()*velocity, velocity


def forecast_window(history, fps):
    """Fit the replay's five observations, including irregular time steps.

    Return the fitted origin and next five positions in native pixels plus
    a causal scale proxy. Its multiplier must be calibrated separately.
    """
    import numpy as np

    if len(history) != 5 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected five observations and positive FPS")
    times = np.asarray([t for t, _ in history], dtype=float)
    points = np.asarray([p for _, p in history], dtype=float)
    if (times.shape != (5,) or points.shape != (5, 2) or not np.isfinite(points).all()
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Expected finite centers at increasing times in seconds")
    times = times-times[-1]
    fit, velocity = _linear_fit(times, points)
    path = fit+np.arange(6)[:, None]/fps*velocity
    residuals = points-(fit+times[:, None]*velocity)
    rms_squared = np.mean((residuals**2).sum(axis=1))
    travel = np.linalg.norm(path[-1]-path[0])
    return path, math.sqrt(4**2+rms_squared+(.25*travel)**2)


class ResidualPaths:
    """Empirical trajectory errors from disjoint calibration groups.

    Supply signed (truth minus fit) residual paths divided by each
    forecast's own positive scale. Keep whole paths together. Each group
    gets equal mass even if a long video contributes more observations.
    """

    def __init__(self, calibration, *, held_out, coverage=.90):
        import numpy as np

        if not calibration or held_out in calibration or not 0 < coverage < 1:
            raise ValueError("Expected disjoint groups and coverage between zero and one")
        chunks = [np.asarray(v, dtype=float) for v in calibration.values()]
        if any(x.ndim != 3 or len(x) == 0 or x.shape[1:] != (6, 2)
               or not np.isfinite(x).all() for x in chunks):
            raise ValueError("Each group needs finite six-position residual paths")
        maxima = sorted(float(np.linalg.norm(x, axis=2).max()) for x in chunks)
        rank = math.ceil((len(chunks)+1)*coverage)
        self.multiplier = maxima[rank-1] if rank <= len(chunks) else None
        self.errors = np.concatenate(chunks)
        self.weights = np.concatenate([np.full(len(x), 1/(len(x)*len(chunks))) for x in chunks])

    def probability(self, path, scale, center, radius):
        """Estimate projected disk intersection, including initial occupancy."""
        import numpy as np

        path = np.asarray(path, dtype=float)
        if path.shape != (6, 2) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Expected six predicted positions and a positive scale")
        hits = projected_hits(path+scale*self.errors, center, radius)
        return float(np.clip(self.weights@hits, 0., 1.))


def synthetic_entry(seed=415):
    """One forecast per independent synthetic track. Never issues a command."""
    import numpy as np

    rng = np.random.default_rng(seed)
    # Five 10 Hz observations. Future acceleration begins at the forecast origin.
    times = np.arange(-4, 1)/10
    design = np.column_stack((np.ones(5), times))
    fit = np.linalg.pinv(design)
    future = np.arange(21)[:, None]/10
    summary = {}
    for acceleration in (0, 15, 45):
        truth, scores = [], []
        for _ in range(500):
            position = np.array([-110., rng.uniform(10, 90)])
            velocity = np.array([80., rng.normal(0, 10)])
            observed = position+times[:, None]*velocity+rng.normal(0, 3, (5, 2))
            actual = position+future*velocity+.5*future**2*rng.normal(0, acceleration, 2)
            truth.append(projected_hits(actual[None], (0, 0), 50)[0])
            # Perturb the five measurements jointly through the fit to preserve
            # the covariance between estimated position and velocity.
            samples = observed+rng.normal(0, 3, (256, 5, 2))
            estimates = fit @ np.concatenate((observed[None], samples))
            straight = estimates[:, :1]+future*estimates[:, 1:]
            curved = straight[1:]+.5*future**2*rng.normal(0, 15, (256, 1, 2))
            hits = projected_hits(straight, (0, 0), 50)
            scores.append((float(hits[0]), hits[1:].mean(), projected_hits(curved, (0, 0), 50).mean()))
        y = np.asarray(truth)
        row = dict(entries=int(y.sum()), tracks=len(y))
        for name, p in zip(("point", "measurement", "acceleration"), np.asarray(scores).T):
            warn = p >= .5
            row[name] = dict(brier=float(np.mean((p-y)**2)), misses=int((~warn & y).sum()),
                             false_alerts=int((warn & ~y).sum()))
        summary[acceleration] = row
    return summary


def synthetic():
    """Replay one noisy bird at 10 Hz. Only the offline warning switch changes."""
    import io
    from unittest.mock import patch

    import numpy as np

    from backend import CSV_COLUMNS, CurtailSwitch, Monitor
    from config import ROTOR_RADIUS_PX, TURBINE_CENTER

    rng = np.random.default_rng(824)
    cx, cy = TURBINE_CENTER
    for gap in (-ROTOR_RADIUS_PX, 5, 70):
        results = {n: [] for n in (1, 3, 5, 10)}
        for _ in range(30):
            monitor = Monitor(None, False, 1, "MIL")
            monitor.birds.motion = None
            switches = {n: CurtailSwitch() for n in results}
            logs = {n: io.StringIO() for n in results}
            writers = {n: csv.writer(stream) for n, stream in logs.items()}
            for writer in writers.values():
                writer.writerow(CSV_COLUMNS)
            streak = 0
            with patch("model.find_birds") as detect:
                for i in range(101):
                    dx, dy = np.rint(rng.normal(0, 3, 2)).astype(int)
                    x = cx - ROTOR_RADIUS_PX - 300 + 5*i + int(dx)
                    y = cy + ROTOR_RADIUS_PX + gap + int(dy)
                    detect.return_value = [dict(bbox=(x-5, y-5, 10, 10), conf=.9,
                                                protected=True, name="Bird")]
                    monitor.step(None, .1)
                    streak = streak + 1 if monitor.threat_ids else 0
                    row = dict(zip(CSV_COLUMNS, monitor.csv_row(i+1, i/10, 0)))
                    for n, switch in switches.items():
                        state = switch.update(streak >= n, .1)
                        sample = dict(row, curtailing=int(state),
                                      threat_ids=row["threat_ids"] if streak >= n else "")
                        writers[n].writerow(sample.values())
            for n, stream in logs.items():
                stream.seek(0)
                rows = list(csv.DictReader(stream))
                if gap < 0:
                    result = score(rows, 6, 1)
                    for ms in (50, 150):
                        result[ms] = score((dict(row, process_ms=ms) for row in rows),
                                           6, 1)["serial_lead_s"]
                    results[n].append(result)
                else:
                    results[n].append(score(rows))

        for n, runs in results.items():
            if gap < 0:
                print(n, "frames: misses", sum(r["missed"] for r in runs),
                      "mean lead (s)", round(sum(r["lead_seconds"] for r in runs)/30, 3),
                      "serial mean at 50/150 ms", [round(sum(r[ms] for r in runs)/30, 3)
                                                   for ms in (50, 150)])
            else:
                counts = [r["false_starts"] for r in runs]
                print(n, "frames: gap (px)", gap, "starts", sum(counts),
                      "clips with false warnings", sum(v > 0 for v in counts))


def grid_windows(windows, shape, phase):
    """Keep crop dimensions and count, moving the centers to a rotating 4×3 grid."""
    height, width = shape[:2]
    for i, (left, top, right, bottom) in enumerate(windows):
        row, col = divmod((phase + 5*i) % 12, 4)
        w, h = right - left, bottom - top
        x = round((width - w) * col / 3)
        y = round((height - h) * row / 2)
        yield x, y, x+w, y+h


def covered(boxes, windows):
    """Count each annotation once, even if multiple windows contain it."""
    windows = list(windows)
    return sum(any(l <= x and t <= y and r >= u and b >= v
                   for l, t, r, b in windows) for x, y, u, v in boxes)


def crop_predictions(image, full, windows, detect):
    """Return native-frame boxes after merging full and zoomed views."""
    from model import compute_iou

    candidates = list(full)
    for left, top, right, bottom in windows:
        for bird in detect(image[top:bottom, left:right]):
            x, y, w, h = bird["bbox"]
            candidates.append(dict(bird, bbox=(x+left, y+top, w, h)))
    kept = []
    for bird in sorted(candidates, key=lambda b: -b["conf"]):
        if all(compute_iou(bird["bbox"], other["bbox"]) < .45 for other in kept):
            kept.append(bird)
    return kept


def unmatched_labels(birds, boxes):
    """One-to-one matches in confidence order at IoU >= 0.5."""
    from model import compute_iou

    remaining = {i: (x, y, u-x, v-y) for i, (x, y, u, v) in enumerate(boxes)}
    for bird in sorted(birds, key=lambda b: -b["conf"]):
        if not remaining:
            break
        overlap = {i: compute_iou(bird["bbox"], box) for i, box in remaining.items()}
        best = max(overlap, key=overlap.get)
        if overlap[best] >= .5:
            del remaining[best]
    return set(remaining)


def match_boxes(birds, boxes, windows=None, sizes=None, *, baseline=None, breakdown=None):
    remaining = unmatched_labels(birds, boxes)
    hits = len(boxes) - len(remaining)
    counts = hits, len(birds) - hits, len(remaining)
    if windows is None:
        return counts
    # Stratify after matching so a partial bird cannot steal a second match.
    if sizes is not None or breakdown is not None:
        for i, (x, y, u, v) in enumerate(boxes):
            inside = covered([boxes[i]], windows)
            side = max(u-x, v-y)
            group = "under16" if side < 16 else "16to31" if side < 32 else "32plus"
            if sizes is not None and inside:
                bucket = sizes.setdefault(group, {"labels": 0, "misses": 0})
                bucket["labels"] += 1
                bucket["misses"] += int(i in remaining)
            if breakdown is not None:
                region = "enclosed" if inside else "outside"
                row = breakdown.setdefault(group, {}).setdefault(
                    region, dict(labels=0, full_hits=0, merged_hits=0, gained=0, lost=0))
                row["labels"] += 1
                row["full_hits"] += int(i not in baseline)
                row["merged_hits"] += int(i not in remaining)
                row["gained"] += int(i in baseline and i not in remaining)
                row["lost"] += int(i not in baseline and i in remaining)
    inside = covered(boxes, windows)
    missed_inside = covered((boxes[i] for i in remaining), windows)
    return (*counts, inside, missed_inside)


def single_window(mask, *, second=False):
    """Prefer compact motion to large sweeps or thin edges. No labels or future frames."""
    import cv2

    height, width = mask.shape
    side = min(320, height, width)
    if side == min(height, width) and height == width:
        return []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w*h < 9 or max(w, h) > side // 2:
            continue
        # Reward filled silhouettes, penalize extreme aspect ratios, cap the size bonus.
        fill = (cv2.contourArea(contour) + 1) / (w*h)
        rank = fill * min(w, h) / max(w, h) * min(32, math.sqrt(w*h))
        left = min(width - side, max(0, x + (w - side)//2))
        top = min(height - side, max(0, y + (h - side)//2))
        candidates.append((rank, (left, top, left + side, top + side)))
    if not candidates:
        return []
    candidates.sort(key=lambda pair: -pair[0])
    best, first = candidates[0]
    if second:
        l, t, r, b = first
        for rank, other in candidates[1:]:
            if rank < .8 * best:
                break
            x, y, u, v = other
            overlap = max(0, min(r, u)-max(l, x)) * max(0, min(b, v)-max(t, y))
            if overlap <= side * side / 4:
                return [first, other]
    return [first]


def replay_detector(folder, weights, stride, sweep=False):
    """Use only local MP4s. Share one full pass and alternate crop timing order."""
    from functools import partial
    import hashlib
    import time
    import cv2
    import numpy as np
    from model import load_model, find_birds, motion_windows

    if not weights.is_file() or weights.suffix != ".pt" or stride < 1:
        raise ValueError("Use a local .pt detector and a positive stride")
    import torch
    detector, coco = load_model(str(weights))
    detector.add_callback("on_predict_start", lambda _: torch.set_num_threads(3))
    if not coco and detector.names != {0: "bird"}:
        raise ValueError("Expected a COCO or single bird detector")

    def detect(image):
        return find_birds(detector, coco, image)

    sizes = (320, 512, 640, 832)
    if sweep and coco:
        raise ValueError("Use single-class bird weights for the size sweep")
    keys = ("full", *sizes) if sweep else ("full", "motion", "grid", "largest", "compact", "selective")
    totals = {key: np.zeros(5, dtype=int) for key in keys}
    by_size = {key: {} for key in keys}
    breakdown = {key: {} for key in keys}
    times = {key: [] for key in totals}
    calls = {key: 0 for key in totals}
    frames = 0
    clips = {}
    for clip, index, mask, boxes in annotations(folder, stride):
        if clip not in clips:
            clips[clip] = []
        clips[clip].append((index, mask, boxes))
    if not clips:
        raise ValueError("No sampled frames")

    clip_results = []
    for offset, (clip, samples) in enumerate(sorted(clips.items())):
        path = folder / (clip + ".mp4")
        if not path.is_file():
            raise FileNotFoundError(path)
        cap = cv2.VideoCapture(str(path.resolve()))
        pos = -1
        per_clip = {key: np.zeros(3, dtype=int) for key in keys}
        try:
            for index, mask, boxes in sorted(samples, key=lambda item: item[0]):
                while pos < index:
                    if not cap.grab():
                        raise ValueError("Video ended before the annotated frame")
                    pos += 1
                ok, image = cap.retrieve()
                if not ok or image.shape[:2] != mask.shape:
                    raise ValueError("Frame and mask must match")
                if frames == 0:
                    detect(image)
                selective = single_window(mask, second=not sweep)
                compact = selective[:1]
                start = time.perf_counter()
                full = detect(image)
                full_ms = 1000 * (time.perf_counter() - start)
                times["full"].append(full_ms)
                filtered = crop_predictions(image, full, [], detect)
                baseline = unmatched_labels(filtered, boxes)
                hits = len(boxes) - len(baseline)
                counts = (hits, len(filtered)-hits, len(baseline))
                totals["full"][:3] += counts
                per_clip["full"] += counts
                if sweep:
                    # Rotate execution order to spread the cost of switching sizes.
                    i = frames % len(sizes)
                    methods = [(size, compact) for size in sizes[i:] + sizes[:i]]
                else:
                    windows = motion_windows(mask, image.shape)
                    grid = list(grid_windows(windows, image.shape, index + offset))
                    methods = [("motion", windows), ("grid", grid),
                               ("largest", windows[:1]), ("compact", compact),
                               ("selective", selective)]
                    if frames % 2:
                        methods.reverse()
                for key, crops in methods:
                    crop_detect = partial(find_birds, detector, coco, pilot_size=key) if sweep else detect
                    calls[key] += len(crops)
                    start = time.perf_counter()
                    birds = crop_predictions(image, full, crops, crop_detect)
                    times[key].append(full_ms + 1000 * (time.perf_counter() - start))
                    counts = match_boxes(birds, boxes, crops, by_size[key],
                                         baseline=baseline, breakdown=breakdown[key])
                    totals[key] += counts
                    per_clip[key] += counts[:3]
                frames += 1
        finally:
            cap.release()
        clip_results.append(per_clip)

    result = dict(clips=len(clips), frames=frames, stride=stride, extra_calls_per_method=calls[320 if sweep else "motion"],
                  sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    for key, (tp, fp, fn, inside, missed) in totals.items():
        result[key] = dict(tp=int(tp), fp=int(fp), fn=int(fn), extra_calls=calls[key],
                           median_ms=float(np.median(times[key])),
                           p95_ms=float(np.percentile(times[key], 95)))
        if key != "full":
            result[key].update(full_vs_merged=breakdown[key],
                               enclosed_by_size=by_size[key], enclosed=int(inside), missed_enclosed=int(missed),
                               missed_not_enclosed=int(fn - missed))
    if not sweep:
        result["selective_vs_compact"] = paired_clip_gain(clip_results, "selective", "compact")
    return result



class Confirmation:
    """Count consecutive, spatially matched detections. Never reuse a missed frame."""

    def __init__(self):
        self.previous = []

    def update(self, birds):
        from scipy.optimize import linear_sum_assignment

        counts = [1] * len(birds)
        if self.previous and birds:
            costs = []
            for old, _ in self.previous:
                x, y, w, h = old["bbox"]
                row = []
                for new in birds:
                    a, b, u, v = new["bbox"]
                    distance = math.hypot(x+w/2-a-u/2, y+h/2-b-v/2)
                    size = max(w, h, u, v, 1)
                    gate = max(8, min(40, size))
                    similar = max(w, h, 1) <= 2*max(u, v, 1) and max(u, v, 1) <= 2*max(w, h, 1)
                    row.append(distance/gate if similar and distance <= gate else 1e6)
                costs.append(row)
            rows, cols = linear_sum_assignment(costs)
            for i, j in zip(rows, cols):
                if costs[i][j] < 1e6:
                    counts[j] = self.previous[i][1]+1
        self.previous = list(zip(birds, counts))
        return counts



ASSOCIATION_MODES = ("base", "adaptive", "hybrid", "guarded", "dwell", "cluster", "overlap")


class ReplayAssociation:
    """Detector-only IDs using the app's assignment cost or a size-aware variant.

    Offline comparison only: no optical tracking, motion gate or species voting.
    """

    def __init__(self, mode="base", *, max_span_frames=8, weak_floor=None, start_radius=None):
        if type(max_span_frames) is not int or max_span_frames < 4:
            raise ValueError("Five observations need a span of at least four frames")
        self.max_span_frames = max_span_frames
        if mode not in ASSOCIATION_MODES:
            raise ValueError("Unknown association mode")
        if weak_floor is not None or start_radius is not None:
            import config
            if mode != "hybrid":
                raise ValueError("Second-stage matching requires hybrid association")
            if weak_floor is not None and not 0 < weak_floor < config.DETECTOR_CONFIDENCE:
                raise ValueError("Weak score must be positive and below the detector threshold")
            if start_radius is not None and not 0 < start_radius < math.inf:
                raise ValueError("Expected a positive finite initial radius")
        self.weak_floor = weak_floor
        self.start_radius = start_radius
        self.last_strong = {}
        self.mode = mode
        self.tracks = {}
        self.next_id = 1
        self.dwell = {}

    def update(self, birds, index, fps):
        from model import Track, bbox_center, compute_iou
        from scipy.optimize import linear_sum_assignment
        import config
        import numpy as np

        now = index/fps
        self.tracks = {i: t for i, t in self.tracks.items()
                       if now-t.history[-1][0] <= config.LOST_TARGET_S+1e-9}
        self.dwell = {i: v for i, v in self.dwell.items() if i in self.tracks}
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
            elapsed = now-last_t
            predicted = np.array(last)
            if len(track.history) > 1:
                first_t, first = track.history[max(0, len(track.history)-3)]
                predicted += (np.array(last)-first)*elapsed/(last_t-first_t)
            size = max(1, *bird["bbox"][2:])
            old_size = max(1, *track.target["bbox"][2:])
            if max(size, old_size) > 3*min(size, old_size):
                return 1e9
            radius = max(10, min(40, max(size, old_size)))+180*elapsed
            distance = math.dist(predicted, bbox_center(bird["bbox"]))
            return distance/radius if distance <= radius else 1e9

        matches = {}
        if previous and birds:
            costs = [[cost(track, bird) for bird in birds] for track in previous]
            if self.mode in ("hybrid", "guarded", "dwell", "cluster", "overlap"):
                # Prefer the longer velocity history only for competing matches.
                valid = np.array(costs) < 1e9
                competing = (valid.sum(axis=0) > 1) | (valid.sum(axis=1)[:, None] > 1)
                for i, j in zip(*np.where(valid & competing)):
                    distance = previous[i].cost(birds[j], now)
                    if distance < 1e9:
                        elapsed = now - previous[i].history[-1][0]
                        limit = 10 + (360 if len(previous[i].history) == 1 else 180)*elapsed
                        costs[i][j] = distance / limit
                    else:
                        costs[i][j] += 1
            rows, cols = linear_sum_assignment(costs)
            matches = {j: previous[i] for i, j in zip(rows, cols) if costs[i][j] < 1e9}
            if self.mode == "overlap":
                # A close bird's box can shift with wing pose beyond the
                # center gate. Only recover recent, unambiguous overlaps.
                shared = np.zeros((len(previous), len(birds)), dtype=bool)
                for i, track in enumerate(previous):
                    if now-track.history[-1][0] > 2/fps+1e-9:
                        continue
                    for j, bird in enumerate(birds):
                        shared[i, j] = compute_iou(track.target["bbox"], bird["bbox"]) >= .5
                used = set(matches.values())
                for i, j in zip(*np.where(shared)):
                    track = previous[i]
                    if track in used or shared[i].sum() != 1 or shared[:, j].sum() != 1:
                        continue
                    # A lone, stale box should not steal a continuous large track.
                    current = matches.get(j)
                    if current and (len(current.history) > 1 or len(track.history) < 2
                                    or now-current.history[-1][0] <= 2/fps+1e-9):
                        continue
                    if min(max(track.target["bbox"][2:]), max(birds[j]["bbox"][2:])) >= 96:
                        matches[j] = track
        if self.start_radius is not None and previous and birds:
            # A first observation has no velocity yet. Keep established matches
            # and require a unique pair among the remaining strong detections.
            used = set(matches.values())
            choices = np.zeros((len(previous), len(birds)), dtype=bool)
            for i, track in enumerate(previous):
                if (track in used or len(track.history) != 1 or
                        abs(now-track.history[-1][0]-1/fps) > 1e-9):
                    continue
                old_size = max(track.target["bbox"][2:])
                for j, bird in enumerate(birds):
                    if j in matches:
                        continue
                    size = max(bird["bbox"][2:])
                    distance = math.dist(track.history[-1][1], bbox_center(bird["bbox"]))
                    choices[i, j] = (max(old_size, size) <= 2*min(old_size, size) and
                                     distance <= self.start_radius)
            for i, j in zip(*np.where(choices)):
                if choices[i].sum() == choices[:, j].sum() == 1:
                    matches[j] = previous[i]

        if weak:
            # Weak hits cannot start a track or extend its lifetime indefinitely.
            used = set(matches.values())
            recent = [t for t in previous if t not in used and len(t.history) >= 2
                      and index-self.last_strong[t.number] <= 2]
            if recent:
                costs = [[cost(track, bird) for bird in weak] for track in recent]
                rows, cols = linear_sum_assignment(costs)
                for i, j in zip(rows, cols):
                    if costs[i][j] < 1e9:
                        matches[len(birds)] = recent[i]
                        birds.append(weak[j])
        visible = []
        for j, bird in enumerate(birds):
            track = matches.get(j)
            if track is None:
                track = Track(self.next_id)
                self.tracks[self.next_id] = track
                self.next_id += 1
            center = bbox_center(bird["bbox"])
            if self.weak_floor is not None and bird["conf"] > config.DETECTOR_CONFIDENCE:
                self.last_strong[track.number] = index
            track.history.append((now, center))
            track.target = bird
            output = dict(bird, track_id=track.number)
            still = False
            if self.mode == "dwell":
                anchor, start, last, count = self.dwell.get(track.number, (center, now, now, 0))
                if math.dist(center, anchor) > 2 or now-last > 2/fps+1e-9:
                    anchor, start, count = center, now, 0
                count += 1
                self.dwell[track.number] = (anchor, start, now, count)
                still = count >= 8 and now-start >= .4-1e-9
            elif self.mode == "cluster":
                # A single noisy center should not reset the entire dwell window.
                history = self.dwell.setdefault(track.number, [])
                if history and index-history[-1][0] > 2:
                    history.clear()
                history.append((index, center))
                while history[0][0] < index-math.ceil(.4*fps):
                    history.pop(0)
                if len(history) >= 8 and index-history[0][0] >= .4*fps:
                    positions = np.array([point for _, point in history])
                    distances = np.linalg.norm(positions-np.median(positions, axis=0), axis=1)
                    drift = np.linalg.norm(positions[-4:].mean(axis=0)-positions[:4].mean(axis=0))
                    still = np.mean(distances <= 3) >= .8 and drift <= 2
            if len(track.history) == 5 and now-track.history[0][0] <= self.max_span_frames/fps+1e-9:
                times = np.array([t for t, _ in track.history])-now
                points = np.array([point for _, point in track.history])
                fit, velocity = _linear_fit(times, points)
                displacement = np.linalg.norm(velocity) * (times[-1]-times[0])
                if not still and (self.mode != "guarded" or displacement >= 6):
                    output["forecast"] = fit+5/fps*velocity
            visible.append(output)
        return visible


def score_identities(labels, outputs, *, history_frames=8, origins=None):
    """Score one clip of (ID, x1, y1, x2, y2) labels against ReplayAssociation.

    Match all detections once in confidence order. A fragment is a return
    after a missed run while continuously annotated. Gaps include terminal
    losses. Five-frame endpoint errors use the labeled identity at the
    origin, regardless of which detections the tracker used for its fit.
    If supplied, append to origins for every eligible opportunity, including
    unprocessed frames. True displacement is for analysis after replay only.
    """
    from model import bbox_center, compute_iou

    if type(history_frames) is not int or history_frames < 4:
        raise ValueError("Expected at least four frames of history")
    truth = {}
    for index, rows in labels.items():
        boxes = {}
        for identity, x, y, u, v in rows:
            if identity is None or identity in boxes or not (x < u and y < v):
                raise ValueError("Expected unique labeled identities and positive boxes")
            boxes[identity] = (x, y, u-x, v-y)
        truth[index] = boxes

    matched = transitions = switches = gaps = fragments = recoveries = 0
    eligible = unmatched = 0
    errors = []
    last = {}
    previous = None
    for index, boxes in sorted(truth.items()):
        if previous is None or index != previous+1:
            last.clear()
        previous = index
        last = {key: value for key, value in last.items() if key in boxes}
        birds = outputs.get(index, [])
        if len({b["track_id"] for b in birds}) != len(birds):
            raise ValueError("Repeated tracker ID in one frame")
        remaining = boxes.copy()
        assigned = {}
        for bird in sorted(birds, key=lambda b: -b["conf"]):
            overlaps = {key: compute_iou(bird["bbox"], box) for key, box in remaining.items()}
            if overlaps and max(overlaps.values()) >= .5:
                key = max(overlaps, key=overlaps.get)
                assigned[key] = bird
                del remaining[key]
            elif "forecast" in bird:
                unmatched += 1

        matched += len(assigned)
        for key in boxes:
            if key not in assigned:
                if key in last and last[key][0] == index-1:
                    gaps += 1
                continue
            bird = assigned[key]
            track = bird["track_id"]
            if key in last:
                frame, old = last[key]
                transitions += 1
                switches += int(track != old)
                if frame < index-1:
                    fragments += 1
                    recoveries += int(track == old)
            last[key] = (index, track)
        for key, box in boxes.items():
            if not all(key in truth.get(t, {}) for t in range(index-history_frames, index+6)):
                continue
            eligible += 1
            bird = assigned.get(key, {})
            target = bbox_center(truth[index+5][key])
            error = None
            if "forecast" in bird:
                error = math.dist(bird["forecast"], target)
                errors.append(error)
            if origins is not None:
                origins.append(dict(frame=index, identity=key, side=max(box[2:]),
                                    displacement=math.dist(bbox_center(box), target),
                                    error=error, stationary_error=None if error is None else
                                    math.dist(bbox_center(bird["bbox"]), target)))
    return dict(matched=matched, transitions=transitions, switches=switches,
                gaps=gaps, fragments=fragments, post_gap_matches=fragments,
                same_id_recoveries=recoveries, eligible=eligible, supported=len(errors),
                unmatched_forecast_boxes=unmatched, errors=errors)


def score_association(labels, outputs):
    """Singleton-run continuity and forecast coverage; labels never drive assignment."""
    from model import compute_iou
    import numpy as np

    switches = transitions = reappearances = eligible = supported = matched = false_forecasts = 0
    errors = []
    speed_rows = {key: dict(eligible=0, supported=0) for key in ("under1", "1to5", "5plus")}
    for index, boxes in labels.items():
        # Count unmatched forecast boxes on every labeled frame, including empty ones.
        forecasts = [b for b in outputs.get(index, []) if "forecast" in b]
        false_forecasts += match_boxes(forecasts, boxes)[1]
    for run in single_bird_runs(labels):
        last_id = last_index = None
        for i, (index, _) in enumerate(run):
            valid_origin = 8 <= i < len(run)-5
            eligible += int(valid_origin)
            if valid_origin:
                points = np.array([center for _, center in run[i-4:i+1]])
                speed = float(np.median(np.linalg.norm(np.diff(points, axis=0), axis=1)))
                group = "under1" if speed < 1 else "1to5" if speed < 5 else "5plus"
                speed_rows[group]["eligible"] += 1
            x, y, u, v = labels[index][0]
            candidates = [b for b in outputs.get(index, [])
                          if compute_iou(b["bbox"], (x, y, u-x, v-y)) >= .5]
            if not candidates:
                continue
            bird = max(candidates, key=lambda b: b["conf"])
            matched += 1
            identity = bird["track_id"]
            if last_id is not None:
                transitions += 1
                switches += int(identity != last_id)
                reappearances += int(index > last_index+1)
            last_id, last_index = identity, index
            if valid_origin and "forecast" in bird:
                supported += 1
                speed_rows[group]["supported"] += 1
                errors.append(float(np.linalg.norm(bird["forecast"]-np.array(run[i+5][1]))))
    return dict(matched=matched, transitions=transitions, singleton_id_changes=switches,
                post_gap_matches=reappearances, eligible=eligible, supported=supported,
                unmatched_forecast_boxes=false_forecasts, errors=errors, by_speed=speed_rows)



def synthetic_association():
    """Stress ID continuity with two crossing synthetic paths and known identities."""
    import numpy as np

    rng = np.random.default_rng(1220)
    summary = {}
    for scenario in ("cross", "gap", "clutter", "slow", "jitter_clutter", "slow_precise"):
        totals = {key: dict(transitions=0, changes=0, forecast_origins=0,
                            clutter_forecasts=0) for key in ASSOCIATION_MODES}
        for _ in range(40):
            trackers = {name: ReplayAssociation(name) for name in totals}
            last = {name: {} for name in totals}
            gap_start = int(rng.integers(21, 28))
            speed = float(rng.uniform(.1, 1) if scenario in ("slow", "slow_precise") else rng.uniform(4, 19))
            size = int(rng.integers(12, 40))
            offset = float(rng.uniform(0, 8))
            for i in range(51):
                records = []
                for identity, x, y in ((1, 640+speed*(i-25), 360-offset),
                                       (2, 640-speed*(i-25), 360+offset)):
                    if scenario in ("gap", "clutter", "jitter_clutter") and identity == 1 and gap_start <= i < gap_start+4:
                        continue
                    jx, jy = rng.normal(0, 1 if scenario == "slow_precise" else 2, 2)
                    records.append((identity, dict(bbox=(x-size/2+jx, y-size/2+jy, size, size), conf=.8)))
                if scenario in ("clutter", "jitter_clutter") and 16 <= i <= 35:
                    jx, jy = rng.normal(0, 1, 2) if scenario == "jitter_clutter" else (0, 0)
                    records.append((0, dict(bbox=(630+jx, 350+jy, size, size), conf=.2)))
                rng.shuffle(records)
                for key, tracker in trackers.items():
                    output = tracker.update([bird for _, bird in records], i, 25)
                    row = totals[key]
                    for (identity, _), bird in zip(records, output):
                        forecast = "forecast" in bird
                        if identity == 0:
                            row["clutter_forecasts"] += int(forecast)
                            continue
                        if identity in last[key]:
                            row["transitions"] += 1
                            row["changes"] += int(last[key][identity] != bird["track_id"])
                        last[key][identity] = bird["track_id"]
                        row["forecast_origins"] += int(forecast)
        summary[scenario] = totals
    return dict(scenarios=summary, clips_per_scenario=40, frames_per_clip=51)


def replay_confirmation(folder, weights, tracking=False):
    """Score thresholds and persistence on the same low-confidence frame stream."""
    import hashlib
    import time
    import cv2
    import numpy as np
    import torch
    import config
    from model import MotionGate, load_model, find_birds

    if not weights.is_file() or weights.suffix != ".pt":
        raise ValueError("Use trusted local .pt weights")
    detector, coco = load_model(str(weights))
    if not coco and detector.names != {0: "bird"}:
        raise ValueError("Expected a COCO or single bird detector")
    high = .35 if coco else .25
    keys = ("high", "low", "confirm2", "confirm3", "confirm5", "motion02", "motion10")
    totals = {key: np.zeros(3, dtype=int) for key in keys}
    first_delays = {key: [] for key in keys}
    matched_clips = dict.fromkeys(keys, 0)
    clip_results = []
    support = {key: [0, 0, 0, 0] for key in ("high", "low", "motion10")}
    observed_errors = {key: [] for key in support}
    tracking_rows = {f"{level}_{mode}": [] for level in ("high", "low")
                     for mode in ASSOCIATION_MODES}
    frames = decoded = 0
    times = []
    clips = {}
    for clip, index, _, boxes in annotations(folder):
        clips.setdefault(clip, {})[index] = boxes
    if not clips:
        raise ValueError("No labeled frames")
    detector.add_callback("on_predict_start", lambda _: torch.set_num_threads(3))
    old = config.CONFIDENCE_THRESHOLD, config.DETECTOR_CONFIDENCE
    config.CONFIDENCE_THRESHOLD = config.DETECTOR_CONFIDENCE = .10

    def detect(image):
        return find_birds(detector, coco, image)

    try:
        for clip, labels in sorted(clips.items()):
            path = folder / (clip + ".mp4")
            if not path.is_file():
                raise FileNotFoundError(path)
            cap = cv2.VideoCapture(str(path.resolve()))
            fps = cap.get(cv2.CAP_PROP_FPS)
            gate, history = MotionGate(), Confirmation()
            first = {}
            observed = {key: {} for key in support}
            trackers = {key: ReplayAssociation(key.split("_")[1]) for key in tracking_rows} if tracking else {}
            track_outputs = {key: {} for key in trackers}
            per_clip = {key: np.zeros(3, dtype=int) for key in keys}
            try:
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError("Expected a positive video FPS")
                for index in range(max(labels)+1):
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError("Video ended before annotated frame")
                    mask = gate.update(image)
                    if not decoded:
                        detect(image)
                    start = time.perf_counter()
                    candidates = crop_predictions(image, detect(image), single_window(mask), detect)
                    counts = history.update(candidates)
                    times.append(1000*(time.perf_counter()-start))
                    decoded += 1
                    for key, tracker in trackers.items():
                        detections = candidates if key.startswith("low") else [b for b in candidates if b["conf"] >= high]
                        track_outputs[key][index] = tracker.update(detections, index, fps)
                    if index not in labels:
                        continue
                    frames += 1
                    outputs = {"high": [b for b in candidates if b["conf"] >= high],
                               "low": candidates}
                    for n in (2, 3, 5):
                        outputs[f"confirm{n}"] = [b for b, count in zip(candidates, counts)
                                                  if b["conf"] >= high or count >= n]
                    for share in (.02, .10):
                        outputs[f"motion{round(share*100):02d}"] = [
                            b for b, count in zip(candidates, counts)
                            if b["conf"] >= high or (count >= 2 and gate.frames > gate.warmup
                                                     and gate.moving_share(b["bbox"]) >= share)]
                    for key, birds in outputs.items():
                        if key in observed:
                            center = matched_singleton(birds, labels[index])
                            if center is not None:
                                observed[key][index] = center
                        result = match_boxes(birds, labels[index])
                        totals[key] += result
                        per_clip[key] += result
                        if result[0] and key not in first:
                            first[key] = index/fps
            finally:
                cap.release()
            for key, t in first.items():
                matched_clips[key] += 1
                first_delays[key].append(t-first["low"])
            clip_results.append({key: counts.tolist() for key, counts in per_clip.items()})
            for key, centers in observed.items():
                values = observation_windows(labels, centers)
                support[key] = [a+b for a, b in zip(support[key], values)]
                observed_errors[key].extend(observed_forecasts(labels, centers, fps))
            for key, outputs in track_outputs.items():
                tracking_rows[key].append(score_association(labels, outputs))
    finally:
        config.CONFIDENCE_THRESHOLD, config.DETECTOR_CONFIDENCE = old
    comparison = paired_clip_gain(clip_results, "motion10", "high")
    tracking_summary = {}
    if tracking:
        for key, rows in tracking_rows.items():
            values = {name: sum(r[name] for r in rows) for name in rows[0] if name not in ("errors", "by_speed")}
            values["by_speed"] = {group: {metric: sum(r["by_speed"][group][metric] for r in rows)
                                           for metric in counts}
                                  for group, counts in rows[0]["by_speed"].items()}
            errors = [e for row in rows for e in row["errors"]]
            values["mean_error_px"] = float(np.mean(errors)) if errors else None
            values["supported_clips"] = sum(r["supported"] > 0 for r in rows)
            tracking_summary[key] = values
    return dict(clips=len(clips), frames=frames, decoded_frames=decoded,
                tracking=tracking_summary,
                positive_clips=sum(row["high"][0]+row["high"][2] > 0 for row in clip_results),
                motion10_vs_high=comparison,
                observed_forecasts={key: dict(origins=len(errors),
                    mean_error_px=dict(zip(("stationary", "linear", "decay"),
                                          np.mean(errors, axis=0).tolist())) if errors else None)
                    for key, errors in observed_errors.items()},
                forecast_support={key: dict(eligible=v[0], current_match=v[1],
                                           consecutive5=v[2], five_in_nine=v[3])
                                  for key, v in support.items()},
                median_stream_ms=float(np.median(times)),
                p95_stream_ms=float(np.percentile(times, 95)),
                high_threshold=high, low_threshold=.10,
                sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                methods={key: dict(tp=int(tp), fp=int(fp), fn=int(fn),
                                   matched_clips=matched_clips[key],
                                   mean_first_match_delay_s=float(np.mean(first_delays[key])) if first_delays[key] else None)
                         for key, (tp, fp, fn) in totals.items()})




def matched_singleton(birds, boxes):
    """Oracle match for scoring observation availability, never live association."""
    from model import compute_iou, bbox_center

    if len(boxes) != 1:
        return None
    x, y, u, v = boxes[0]
    for bird in sorted(birds, key=lambda b: -b["conf"]):
        if compute_iou(bird["bbox"], (x, y, u-x, v-y)) >= .5:
            return bbox_center(bird["bbox"])
    return None


def observation_windows(labels, observed):
    """Count eligible origins and observed-history coverage, without inventing missing boxes."""
    eligible = current = consecutive = tolerant = 0
    for run in single_bird_runs(labels):
        # Require nine possible observed frames and five future labels.
        for i in range(8, len(run)-5):
            index = run[i][0]
            eligible += 1
            if index not in observed:
                continue
            current += 1
            consecutive += all(j in observed for j in range(index-4, index+1))
            tolerant += sum(j in observed for j in range(index-8, index+1)) >= 5
    return eligible, current, consecutive, tolerant



def observed_forecasts(labels, observed, fps):
    """Fit the last five oracle-matched centers, retaining their frame times."""
    import numpy as np

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected positive FPS")
    for run in single_bird_runs(labels):
        for i in range(8, len(run)-5):
            index = run[i][0]
            if index not in observed:
                continue
            history = [j for j in range(index-8, index+1) if j in observed][-5:]
            if len(history) < 5:
                continue
            points = np.array([observed[j] for j in history])
            t = (np.array(history)-index)/fps
            centered = t-t.mean()
            velocity = centered @ points / (centered @ centered)
            fit = points.mean(axis=0)-t.mean()*velocity
            dt = 5/fps
            rate = math.log(2)/.25
            predictions = (points[-1], fit+dt*velocity,
                           fit-math.expm1(-rate*dt)/rate*velocity)
            future = np.array(run[i+5][1])
            yield [float(np.linalg.norm(p-future)) for p in predictions]


def paired_clip_gain(rows, method, baseline):
    """Bootstrap whole clips, never individual adjacent frames."""
    import numpy as np

    counts = np.array([row[method] for row in rows])
    base = np.array([row[baseline] for row in rows])
    labels = counts[:, 0]+counts[:, 2]
    delta = counts[:, 0]-base[:, 0]
    fp_delta = counts[:, 1]-base[:, 1]
    if not labels.sum():
        return None
    draws = np.random.default_rng(415).integers(len(rows), size=(2000, len(rows)))
    denom = labels[draws].sum(axis=1)
    valid = denom > 0
    gains = 100*delta[draws].sum(axis=1)[valid]/denom[valid]
    return dict(recall_gain_pp=float(100*delta.sum()/labels.sum()),
                recall_gain_95pct_pp=np.percentile(gains, [2.5, 97.5]).tolist(),
                extra_unmatched=int(fp_delta.sum()),
                improved_clips=int(sum(delta > 0)), worsened_clips=int(sum(delta < 0)),
                tied_clips=int(sum(delta == 0)))


def single_bird_runs(labels):
    """Only uninterrupted singleton labels; do not infer identities across gaps."""
    run = []
    for index, boxes in sorted(labels.items()):
        if run and (index != run[-1][0]+1 or len(boxes) != 1):
            yield run
            run = []
        if len(boxes) == 1:
            x, y, u, v = boxes[0]
            run.append((index, ((x+u)/2, (y+v)/2)))
    if run:
        yield run


def forecast_errors(run, fps, horizons=(5, 10, 25)):
    """Conditional on annotated centers, estimate future image-plane errors."""
    import numpy as np
    from backend import FlightPath

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive video FPS")
    path, uncertain = FlightPath(), FlightPath()
    points = np.array([point for _, point in run])
    if not len(points):
        return
    for i, (x, y) in enumerate(points):
        state = path.update(x, y, 1/fps)
        wide = uncertain.update(x, y, 1/fps)
        if i == 0:
            # Initial velocity is unknown; compare a 100 px/s prior to 1 px/s.
            covariance = uncertain.kf.errorCovPost.copy()
            covariance[2, 2] = covariance[3, 3] = 100**2
            uncertain.kf.errorCovPost = covariance
        if i < 4:
            continue
        recent = points[i-4:i+1]
        # Least squares slope for five equally spaced observations.
        offsets = np.arange(-4, 1, dtype=float)
        velocity = (offsets+2) @ recent / 10
        fit = recent.mean(axis=0)+2*velocity
        for n in horizons:
            if i+n >= len(points):
                continue
            future = points[i+n]
            predictions = (points[i], fit+n*velocity,
                           np.array([state["x"], state["y"]])+n/fps*np.array([state["vx"], state["vy"]]),
                           np.array([wide["x"], wide["y"]])+n/fps*np.array([wide["vx"], wide["vy"]]))
            yield n, [float(np.linalg.norm(p-future)) for p in predictions]


def replay_trajectory(folder):
    """Measure forecast error before adding detector and identity errors."""
    import cv2
    import numpy as np

    clips = {}
    for clip, index, _, boxes in annotations(folder):
        clips.setdefault(clip, {})[index] = boxes
    if not clips:
        raise ValueError("No labeled frames")
    totals = {n: [] for n in (5, 10, 25)}
    clip_means = {n: [] for n in totals}
    for name, labels in sorted(clips.items()):
        path = folder / (name + ".mp4")
        if not path.is_file():
            raise FileNotFoundError(path)
        cap = cv2.VideoCapture(str(path.resolve()))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Expected a positive video FPS")
        if abs(fps-25) > .01:
            raise ValueError("Forecast comparison expects 25 FPS clips")
        errors = {n: [] for n in totals}
        for run in single_bird_runs(labels):
            for n, e in forecast_errors(run, fps):
                errors[n].append(e)
        for n, values in errors.items():
            if values:
                totals[n].extend(values)
                clip_means[n].append(np.mean(values, axis=0))
    result = {}
    for n, values in totals.items():
        if not values:
            continue
        a = np.asarray(values)
        means = np.asarray(clip_means[n])
        result[n] = dict(horizon_s=n/25, origins=len(a), clips=len(means),
                         methods={key: dict(mean_error_px=float(a[:, i].mean()),
                                            mean_per_clip_px=float(means[:, i].mean()),
                                            median_px=float(np.median(a[:, i])),
                                            p95_px=float(np.percentile(a[:, i], 95)))
                                  for i, key in enumerate(("stationary", "linear5", "kalman", "wide_prior"))})
    return dict(clips=len(clips), horizons=result)



def extrapolate_recent(points, steps, fps):
    """Two causal five-observation forecasts, with and without velocity decay."""
    import numpy as np

    recent = np.asarray(points, dtype=float)
    if recent.shape != (5, 2) or not np.isfinite(recent).all() or not math.isfinite(steps) or steps < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected five finite centers and a nonnegative horizon")
    slope = np.arange(-2, 3) @ recent / 10
    fit = recent.mean(axis=0)+2*slope
    # Integrate exponentially decaying velocity with a 0.25 s half-life.
    rate = math.log(2)/.25
    effective = -math.expm1(-rate*steps/fps)*fps/rate
    return recent[-1], fit+steps*slope, fit+effective*slope


def trajectory_intervals(calibration, evaluation, horizons=(5, 13, 25, 50, 125), fps=25, coverage=.90):
    """Use clip maxima for simultaneous endpoint disks at each horizon.

    Each split maps clip IDs to lists of contiguous, single-ID center runs.
    Intervals apply separately per method and horizon, conditional on having
    enough observations. No distributional claim across sites or cameras.
    """
    import numpy as np

    if not calibration or not evaluation or calibration.keys() & evaluation.keys():
        raise ValueError("Use two nonempty disjoint clip sets")
    if not 0 < coverage < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive FPS and coverage between zero and one")
    results = {}
    for n in horizons:
        if not isinstance(n, int) or n < 1:
            raise ValueError("Use positive integer frame offsets")

        def errors(clips):
            by_clip = []
            for runs in clips.values():
                rows = []
                for run in runs:
                    points = np.asarray(run, dtype=float)
                    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
                        raise ValueError("Expected finite two-dimensional centers")
                    if len(points) < n+5:
                        continue
                    windows = np.lib.stride_tricks.sliding_window_view(points, n+5, axis=0)
                    recent, future = windows[:, :, :5], windows[:, :, 5:]
                    velocity = (recent @ np.arange(-2, 3)) / 10
                    fit = recent.mean(axis=2)+2*velocity
                    steps = np.arange(1, n+1)
                    rate = math.log(2)/(.25*fps)
                    decay = -np.expm1(-rate*steps)/rate
                    paths = (recent[:, :, -1:], fit[:, :, None]+velocity[:, :, None]*steps,
                             fit[:, :, None]+velocity[:, :, None]*decay)
                    rows.append(np.stack([np.linalg.norm(p-future, axis=1) for p in paths], axis=1))
                if rows:
                    by_clip.append(np.concatenate(rows))
            return by_clip

        cal, test = errors(calibration), errors(evaluation)
        rank = math.ceil((len(cal)+1)*coverage)
        result = dict(seconds=n/fps, calibration_clips=len(cal), evaluation_clips=len(test),
                      origins=sum(map(len, test)), methods={})
        results[n] = result
        if not test:
            continue
        pooled = np.concatenate(test)
        for i, name in enumerate(("stationary", "linear", "decay")):
            maxima = sorted(float(r[:, i, -1].max()) for r in cal)
            radius = maxima[rank-1] if rank <= len(cal) else None
            result["methods"][name] = dict(
                ade=float(pooled[:, i].mean()), fde=float(pooled[:, i, -1].mean()),
                radius=radius, clips_covered=None if radius is None else
                sum(int(r[:, i, -1].max() <= radius) for r in test))
    return results


def apparent_shift(before, after):
    """Approximate background translation; weak estimates are explicitly unknown."""
    import cv2
    import numpy as np

    def gray(frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180),
                          interpolation=cv2.INTER_AREA).astype(np.float32)
    a, b = gray(before), gray(after)
    if min(a.std(), b.std()) < 4:
        return None
    window = cv2.createHanningWindow((320, 180), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    if not math.isfinite(response) or response < .25 or abs(dx) > 16 or abs(dy) > 9:
        return None
    return math.hypot(dx*before.shape[1]/320, dy*before.shape[0]/180)


def replay_gaps(folder):
    """Paired forecast comparison with a simulated four-frame observation gap."""
    import cv2
    import numpy as np

    clips = {}
    for clip, index, _, boxes in annotations(folder):
        clips.setdefault(clip, {})[index] = boxes
    if not clips:
        raise ValueError("No labeled frames")
    buckets = {}
    methods = ("stationary", "linear5", "decay")
    for clip, labels in sorted(clips.items()):
        path = folder / (clip+".mp4")
        if not path.is_file():
            raise FileNotFoundError(path)
        cap = cv2.VideoCapture(str(path.resolve()))
        frames = []
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or abs(fps-25) > .01:
                raise ValueError("Expected 25 FPS clips")
            for _ in range(max(labels)+1):
                ok, image = cap.read()
                if not ok:
                    raise ValueError("Video ended before annotated frame")
                # Store small copies; shift is reported in native pixels.
                if image.shape[:2] != (720, 1280):
                    raise ValueError("Expected native 1280x720 frames")
                frames.append(cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA))
        finally:
            cap.release()
        for run in single_bird_runs(labels):
            points = np.array([point for _, point in run])
            for i in range(8, len(points)):
                index = run[i][0]
                shift = apparent_shift(frames[index-4], frames[index])
                # Frames are stored at half native resolution (1280x720).
                camera = "unknown" if shift is None else "shift" if 2*shift >= 6 else "low_shift"
                speed = float(np.median(np.linalg.norm(np.diff(points[i-4:i+1], axis=0), axis=1)))
                speed_group = "speed_under5" if speed < 5 else "speed_5to20" if speed < 20 else "speed_20plus"
                for horizon in (5, 10, 25):
                    if i+horizon >= len(points):
                        continue
                    future = points[i+horizon]
                    for gap in (0, 4):
                        last = i-gap
                        preds = extrapolate_recent(points[last-4:last+1], horizon+gap, fps)
                        errors = [float(np.linalg.norm(p-future)) for p in preds]
                        for group in ("all", camera, speed_group):
                            bucket = buckets.setdefault((gap, horizon, group), {})
                            bucket.setdefault(clip, []).append(errors)
    result = {}
    for (gap, horizon, group), by_clip in sorted(buckets.items()):
        values = np.array([e for errors in by_clip.values() for e in errors])
        means = np.array([np.mean(errors, axis=0) for errors in by_clip.values()])
        row = dict(origins=len(values), clips=len(means),
                   methods={name: dict(mean_px=float(values[:, j].mean()),
                                      clip_mean_px=float(means[:, j].mean()),
                                      p95_px=float(np.percentile(values[:, j], 95)))
                            for j, name in enumerate(methods)})
        result.setdefault(f"gap{gap}", {}).setdefault(str(horizon/25), {})[group] = row
    return dict(clips=len(clips), results=result)


def annotations(folder, stride=1):
    """Sample every Nth labeled frame per clip, starting with the first."""
    indices = {}
    seen = set()
    for path in sorted(folder.glob("*.png")):
        clip, _, frame = path.stem.rpartition("_")
        if not clip or not frame.isdecimal() or (clip, int(frame)) in seen:
            raise ValueError("Expected unique clip_frame.png names")
        seen.add((clip, int(frame)))
        indices.setdefault(clip, []).append((int(frame), path))
    for clip, entries in indices.items():
        for frame, path in sorted(entries)[::stride]:
            mask, boxes = read_sample(path)
            yield clip, frame, mask, boxes


def read_sample(path):
    import cv2
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Unreadable mask: {path.name}")
    h, w = mask.shape
    boxes = []
    for line in path.with_suffix(".txt").read_text().splitlines():
        x, y, u, v = map(float, line.split())
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            raise ValueError(f"Invalid annotation for {path.name}")
        boxes.append((x, y, u, v))
    return mask, boxes


def compare_crops(folder):
    """Read native motion masks and same-stem pixel xyxy labels: clip_frame.png/.txt."""
    import numpy as np
    from model import motion_windows

    clips = {}
    calls = frames = 0
    for clip, frame, mask, boxes in annotations(folder):
        windows = motion_windows(mask, mask.shape)
        frames += 1
        calls += len(windows)
        # Average all start phases instead of selecting a favorable grid alignment.
        counts = clips.setdefault(clip, np.zeros(14, dtype=int))
        counts[0] += len(boxes)
        counts[1] += covered(boxes, windows)
        for phase in range(12):
            grid = grid_windows(windows, mask.shape, phase + int(frame))
            counts[2+phase] += covered(boxes, grid)

    rows = np.array([c for c in clips.values() if c[0]])
    if not len(rows):
        raise ValueError("No annotated birds")
    totals = rows.sum(axis=0)
    delta = rows[:, 1] - rows[:, 2:].mean(axis=1)
    result = dict(clips=len(clips), positive_clips=len(rows), frames=frames,
                  boxes=int(totals[0]), crops_per_method=calls, motion=int(totals[1]),
                  grid_by_phase=totals[2:].tolist(), grid_mean=float(totals[2:].mean()),
                  motion_wins=int(sum(delta > 0)), ties=int(sum(delta == 0)),
                  gain_pp=100*delta.sum()/totals[0])
    if len(rows) > 1:
        # Paired cluster bootstrap: keep all frames and phases of a clip together.
        rng = np.random.default_rng(415)
        draws = rng.integers(len(rows), size=(2000, len(rows)))
        gains = 100*delta[draws].sum(axis=1)/rows[draws, 0].sum(axis=1)
        result["gain_95pct_pp"] = np.percentile(gains, [2.5, 97.5]).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--paced", type=Path, help="clocked replay of a local constant-FPS video")
    mode.add_argument("--crops", type=Path, help="folder of clip_frame.png masks and pixel xyxy .txt labels")
    mode.add_argument("--review", type=Path, help="CSV manifest of reviewed telemetry clips")
    mode.add_argument("--association-synthetic", action="store_true", help="stress two known synthetic identities")
    mode.add_argument("--entry-synthetic", action="store_true", help="score simulated 2D entry probabilities")
    mode.add_argument("--synthetic", action="store_true", help="compare warning delays on simulated flights")
    mode.add_argument("--quiet", action="store_true", help="reviewed clip with no projected entry")
    mode.add_argument("--entry", type=float, help="first projected crossing, in seconds")
    parser.add_argument("--policy", choices=("fifo", "alternate", "latest"), help="paced frame selection")
    parser.add_argument("--size", type=int, choices=(320, 512, 640, 832), help="paced input size")
    parser.add_argument("--frames", type=int, help="paced frame limit (default 125)")
    parser.add_argument("--render", type=Path, help="save a new MP4 after timed replay")
    parser.add_argument("--association", choices=PACED_MODES, help="paced tracking mode")
    parser.add_argument("--track", type=int, help="verified bird ID in this run; omit for a missed bird")
    parser.add_argument("--weights", type=Path, help="trusted local .pt detector for --crops or --paced")
    parser.add_argument("--stride", type=int, help="every Nth labeled frame per clip for --weights")
    parser.add_argument("--sweep", action="store_true", help="compare compact crop sizes with one-class weights")
    parser.add_argument("--confidence", type=float, help="offline replay threshold for both full frame and crops")
    parser.add_argument("--gaps", action="store_true", help="forecast with four simulated missed observations")
    parser.add_argument("--trajectory", action="store_true", help="compare forecasts from single-bird labels at 25 FPS")
    parser.add_argument("--temporal", action="store_true", help="compare consecutive confirmation on all frames")
    parser.add_argument("--required-lead", type=float, help="preregistered lead target for --review")
    parser.add_argument("--tracking", action="store_true", help="add detector-only track association comparison to --temporal")
    args = parser.parse_args()
    if args.paced:
        if (not args.weights or args.log or args.track is not None or args.required_lead is not None
                or args.stride is not None or args.confidence is not None or args.gaps or args.temporal
                or args.trajectory or args.sweep or args.tracking):
            parser.error("--paced needs --weights and accepts --policy, --size, --frames, --association and --render")
        if args.render and (args.render.suffix.lower() != ".mp4" or args.render.exists()
                            or not args.render.parent.is_dir()):
            parser.error("--render needs a new .mp4 path in an existing directory")
        import contextlib
        import sys
        import cv2
        cv2.setNumThreads(1)
        with contextlib.redirect_stdout(sys.stderr):
            result = paced_video(args.paced, args.weights, policy=args.policy or "latest",
                                 size=args.size or 832, frames=125 if args.frames is None else args.frames,
                                 association=args.association or "hybrid")
        print(json.dumps(result, allow_nan=False), flush=True)
        if args.render:
            from frontend import render_paced
            render_paced(args.paced, result, args.render)
        raise SystemExit
    if args.policy or args.size or args.frames is not None or args.render or args.association:
        parser.error("--policy, --size, --frames, --association and --render require --paced")
    if args.tracking and not args.temporal:
        parser.error("--tracking needs --temporal")
    if args.review:
        if args.required_lead is None or args.log or args.track is not None or args.weights or args.stride is not None or args.sweep or args.confidence is not None or args.temporal or args.trajectory or args.gaps:
            parser.error("--review needs only --required-lead")
        print(json.dumps(review_batch(args.review, args.required_lead), indent=2))
        raise SystemExit
    if args.required_lead is not None:
        parser.error("--required-lead needs --review")
    if args.gaps and (not args.crops or args.weights or args.trajectory or args.temporal or args.sweep or args.confidence is not None or args.stride is not None):
        parser.error("--gaps needs --crops only")
    if args.trajectory and (not args.crops or args.weights or args.temporal or args.sweep or args.confidence is not None or args.stride is not None):
        parser.error("--trajectory needs --crops only")
    if args.temporal and (not args.crops or not args.weights or args.sweep or args.confidence is not None or args.stride is not None):
        parser.error("--temporal needs --crops and --weights only (fixed thresholds, all frames)")
    if args.confidence is not None:
        if not args.weights or not 0 < args.confidence < 1:
            parser.error("--confidence needs --weights and a value between 0 and 1")
        import config
        config.CONFIDENCE_THRESHOLD = config.DETECTOR_CONFIDENCE = args.confidence
    if args.sweep and not args.weights:
        parser.error("--sweep needs --crops and --weights")
    if (args.weights and not args.crops) or (args.stride is not None and not args.weights):
        parser.error("Use --crops DIR --weights FILE [--stride N]")
    if args.crops:
        if args.log or args.track is not None:
            parser.error("Crop comparison takes no telemetry or track")
        if args.gaps:
            result = replay_gaps(args.crops)
        elif args.trajectory:
            result = replay_trajectory(args.crops)
        elif args.temporal:
            result = replay_confirmation(args.crops, args.weights, args.tracking)
        elif args.weights:
            result = replay_detector(args.crops, args.weights, 1 if args.stride is None else args.stride, args.sweep)
            if args.confidence is not None:
                result["confidence"] = args.confidence
        else:
            result = compare_crops(args.crops)
        print(json.dumps(result, indent=2))
        raise SystemExit
    if args.association_synthetic or args.entry_synthetic:
        if args.log or args.track is not None:
            parser.error("Synthetic checks take no file or track")
        print(json.dumps(synthetic_entry() if args.entry_synthetic else synthetic_association(), indent=2))
        raise SystemExit
    if args.synthetic:
        if args.log or args.track is not None:
            parser.error("Synthetic checks take no file or track")
        synthetic()
        raise SystemExit
    if not args.log:
        parser.error("Provide a telemetry CSV")
    with args.log.open(newline="") as stream:
        print(json.dumps(score(csv.DictReader(stream), args.entry, args.track), indent=2))
