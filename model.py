import math
import os
from collections import deque
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import config


class MotionGate:
    """Reject stationary background detections using recent frame history."""

    def __init__(self, min_moving: float = None, warmup_frames: int = None, var_threshold: float = None):
        threshold = config.MOTION_VAR_THRESHOLD if var_threshold is None else var_threshold
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=threshold, detectShadows=False
        )
        self.min_moving = config.MOTION_MIN_SHARE if min_moving is None else min_moving
        self.warmup = config.MOTION_WARMUP_FRAMES if warmup_frames is None else warmup_frames
        self.frames = 0
        self.mask = None

    def update(self, frame):
        self.frames += 1
        self.mask = self.subtractor.apply(frame)
        return self.mask

    def moving_share(self, bbox) -> float:
        x, y, w, h = (int(v) for v in bbox)
        pad = max(2, int(0.25 * max(w, h)))
        height, width = self.mask.shape[:2]
        y0, y1 = max(0, y - pad), min(height, y + h + pad)
        x0, x1 = max(0, x - pad), min(width, x + w + pad)
        region = self.mask[y0:y1, x0:x1]
        return float(np.count_nonzero(region)) / region.size if region.size else 0.0

    def keep(self, birds: list) -> list:
        if self.mask is None or self.frames <= self.warmup:
            return birds
        return [bird for bird in birds if self.moving_share(bird["bbox"]) >= self.min_moving]


class Stabilizer:
    """Cancel small camera shake by phase-correlating against a textured reference."""

    def __init__(self):
        self.reference = None
        self.rejected = 0

    def apply(self, frame):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if w > 960:
            gray = cv2.resize(gray, (960, max(1, round(960 * h / w))), interpolation=cv2.INTER_AREA)
        gray = gray.astype(np.float32)
        if self.reference is None or gray.shape != self.reference.shape:
            if gray.std() > 4:
                self.reference = gray
            return frame
        (dx, dy), score = cv2.phaseCorrelate(self.reference, gray)
        dx *= w / gray.shape[1]
        dy *= h / gray.shape[0]
        if score < 0.25 or abs(dx) > 0.04 * w or abs(dy) > 0.04 * h:
            self.rejected += 1
            return frame
        matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
        return cv2.warpAffine(frame, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def infer_size(frame, max_size: int) -> int:
    if not isinstance(frame, np.ndarray):
        return max_size
    side = max(frame.shape[:2])
    return min(max_size, max(320, ((side + 31) // 32) * 32))


class TwoStageModel:
    def __init__(self, detector_path: str, classifier_path: str):
        from ultralytics import YOLO
        self.detector = YOLO(detector_path)
        self.classifier = YOLO(classifier_path)
        self.names = dict(config.TAXONOMY)

    def predict(self, source, verbose: bool = False):
        size = infer_size(source, config.DETECTOR_SIZE)
        return self.detector.predict(source=source, verbose=verbose, imgsz=size, conf=config.DETECTOR_CONFIDENCE)


def load_model(model_path: str = None):
    if model_path == "two-stage":
        return TwoStageModel(config.DETECTOR_PATH, config.CLASSIFIER_PATH), False
    if model_path is None:
        if os.path.isfile(config.DETECTOR_PATH) and os.path.isfile(config.CLASSIFIER_PATH):
            return TwoStageModel(config.DETECTOR_PATH, config.CLASSIFIER_PATH), False
        model_path = config.MODEL_PATH
    from ultralytics import YOLO
    model = YOLO(model_path)
    return model, model.names.get(config.COCO_BIRD_CLASS) == "bird"


def square_crop(frame, x1, y1, x2, y2, pad: float = 0.15):
    side = max(x2 - x1, y2 - y1) * (1.0 + pad)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    height, width = frame.shape[:2]
    a, b = int(max(0, cx - side / 2.0)), int(max(0, cy - side / 2.0))
    c, d = int(min(width, cx + side / 2.0)), int(min(height, cy + side / 2.0))
    return frame[b:d, a:c]


def identify(classifier, frame, boxes) -> list:
    species = [config.UNIDENTIFIED_BIRD + (0.0,)] * len(boxes)
    big = [i for i, (x1, y1, x2, y2) in enumerate(boxes) if max(x2 - x1, y2 - y1) >= config.MIN_IDENTIFY_PX]
    if not big:
        return species

    crops = [square_crop(frame, *boxes[i]) for i in big]
    flipped = [cv2.flip(crop, 1) for crop in crops]
    results = classifier.predict(source=crops + flipped, verbose=False, imgsz=224)
    n = len(crops)
    for idx, i in enumerate(big):
        probs = 0.5 * (results[idx].probs.data.cpu().numpy() + results[idx + n].probs.data.cpu().numpy())
        top = int(np.argmax(probs))
        top_conf = float(probs[top])
        cls = config.CLASSIFIER_FOLDERS.get(classifier.names[top])
        if cls is not None and top_conf >= config.SPECIES_MIN_CONFIDENCE:
            species[i] = config.TAXONOMY[cls] + (top_conf,)
    return species


def find_birds(model, is_coco: bool, frame, *, pilot_size=None, pilot_confidence=None) -> list:
    if pilot_confidence is not None and (pilot_size is None or not 0 < pilot_confidence < 1):
        raise ValueError("pilot_confidence requires pilot_size and a threshold in (0, 1)")
    if pilot_size is not None:
        if isinstance(model, TwoStageModel) or model.names != {0: "bird"}:
            raise ValueError("pilot_size requires a single-class bird detector")
        if pilot_size not in (320, 512, 640, 832):
            raise ValueError(f"Unsupported pilot_size: {pilot_size}")

    if isinstance(model, TwoStageModel):
        boxes = model.predict(frame)[0].boxes
        if len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        return [
            {
                "bbox": (x1, y1, x2 - x1, y2 - y1),
                "name": name,
                "protected": protected,
                "conf": float(conf),
                "species_conf": species_conf,
            }
            for (x1, y1, x2, y2), conf, (name, protected, species_conf) in zip(
                xyxy, confs, identify(model.classifier, frame, xyxy)
            )
        ]

    generic = model.names == {0: "bird"}
    if generic:
        imgsz = pilot_size or infer_size(frame, config.DETECTOR_SIZE)
        conf = config.DETECTOR_CONFIDENCE if pilot_confidence is None else pilot_confidence
        results = model.predict(source=frame, verbose=False, imgsz=imgsz, conf=conf)
    elif is_coco:
        results = model.predict(
            source=frame,
            verbose=False,
            imgsz=infer_size(frame, config.INFERENCE_SIZE),
            conf=config.CONFIDENCE_THRESHOLD,
            classes=[config.COCO_BIRD_CLASS],
        )
    else:
        results = model.predict(
            source=frame,
            verbose=False,
            imgsz=infer_size(frame, config.INFERENCE_SIZE),
            conf=min(config.CLASS_CONFIDENCE.values()),
        )

    boxes = results[0].boxes
    if len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    birds = []
    for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, classes):
        if is_coco or generic:
            name, protected = config.UNCLASSIFIED_BIRD
        elif cls in config.TAXONOMY and conf >= config.CLASS_CONFIDENCE.get(cls, config.CONFIDENCE_THRESHOLD):
            name, protected = config.TAXONOMY[cls]
        else:
            continue
        birds.append({"bbox": (x1, y1, x2 - x1, y2 - y1), "name": name, "protected": protected, "conf": float(conf)})
    return birds


def outside_ignore_regions(birds: list, regions=None) -> list:
    regions = config.IGNORE_REGIONS if regions is None else regions
    if not regions:
        return birds
    kept = []
    for bird in birds:
        cx, cy = bbox_center(bird["bbox"])
        if not any(rx <= cx < rx + rw and ry <= cy < ry + rh for rx, ry, rw, rh in regions):
            kept.append(bird)
    return kept


def bbox_center(bbox):
    x, y, w, h = bbox
    return x + w / 2.0, y + h / 2.0


def compute_iou(box_a, box_b) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.0


def suppress_overlapping(birds: list, iou_limit: float = 0.45) -> list:
    kept = []
    for bird in sorted(birds, key=lambda b: -b["conf"]):
        if all(compute_iou(bird["bbox"], other["bbox"]) < iou_limit for other in kept):
            kept.append(bird)
    return kept


@dataclass(frozen=True)
class _Sighting:
    frame: int
    x: float
    y: float
    size: float
    confidence: float
    patch: np.ndarray = field(default=None, repr=False, compare=False)


class DaboisTracker:
    """Causal daboisv1 tracker. One instance per constant-rate video, in source pixels."""

    floor = 0.20
    lead_seconds = 0.20
    _reject = 1e6

    def __init__(self, fps, width=1280):
        if not math.isfinite(fps) or fps <= 0 or width <= 0:
            raise ValueError("Expected a positive frame rate and width")
        self.fps = fps
        self.scale = width / 1280
        self.gray = deque(maxlen=10)
        self.tracks = {}
        self.next_id = 1
        self.index = -1

    def foreground(self, frame):
        """Keep pixels differing from several old frames. Ignore widespread camera movement."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        self.gray.append(gray)
        if len(self.gray) < 4:
            return []
        dist = cv2.absdiff(gray, self.gray[-4])
        for offset in (6, 9):
            if len(self.gray) > offset:
                dist = cv2.min(dist, cv2.absdiff(gray, self.gray[-1-offset]))
        mask = cv2.threshold(dist, 22, 255, cv2.THRESH_BINARY)[1]
        if cv2.countNonZero(mask) > gray.size * .05:
            return []
        side = 2 * round(3 * self.scale) + 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))
        boxes = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            box = cv2.boundingRect(contour)
            w, h = box[2:]
            if min(w, h) < 6 * self.scale or max(w, h) > 6 * min(w, h):
                continue
            if 12 * self.scale <= max(w, h) <= 170 * self.scale:
                if cv2.contourArea(contour) >= max(48 * self.scale ** 2, w * h * .16):
                    boxes.append(box)
        return boxes if len(boxes) <= 16 else []

    @staticmethod
    def _velocity(points):
        # Fit against actual frame numbers so skipped detections do not inflate speed.
        mean = sum(p.frame for p in points) / len(points)
        denom = sum((p.frame - mean) ** 2 for p in points)
        vx = sum((p.frame - mean) * (p.x - points[-1].x) for p in points) / denom
        vy = sum((p.frame - mean) * (p.y - points[-1].y) for p in points) / denom
        return vx, vy

    @staticmethod
    def _patch(gray, x, y, size):
        if gray is None:
            return None
        radius = min(96, int(.85 * size + 4))
        side = 2 * radius + 1
        return cv2.getRectSubPix(gray, (side, side), (x, y))

    @staticmethod
    def _flow_offset(first, last):
        """Estimate residual displacement inside two bird-centered patches."""
        if first is None or last is None:
            return None
        radius = min(len(first), len(last)) // 2

        def crop(patch):
            start = len(patch) // 2 - radius
            end = start + 2 * radius + 1
            return patch[start:end, start:end]

        axis = np.linspace(-.32, .32, 5, dtype=np.float32) * radius + radius
        grid = np.array([(x, y) for x in axis for y in axis], dtype=np.float32)
        side = max(7, 2 * int(.15 * radius) + 1)
        end, status, _ = cv2.calcOpticalFlowPyrLK(
            crop(first), crop(last), grid, None, winSize=(side, side), maxLevel=1
        )
        if end is None:
            return None
        delta = end - grid
        valid = (status.ravel() != 0) & (np.linalg.norm(delta, axis=1) < .6 * radius)
        if np.count_nonzero(valid) < 5:
            return None
        dx, dy = np.median(delta[valid], axis=0)
        return float(dx), float(dy)

    def _forecast_velocity(self, points):
        """Use pixel motion only for forecasts, keeping it out of association."""
        recent = points[-4:]
        last = recent[-1]
        if last.patch is None:
            return self._velocity(points), points

        # Register each small patch against the latest one. The residual is
        # relative to moving crop centers. Subtract it from the older center.
        aligned = []
        for p in recent[:-1]:
            shift = self._flow_offset(p.patch, last.patch)
            if shift is None:
                if p is recent[-3]:
                    return self._velocity(points), points
                shift = (0., 0.)
            aligned.append(replace(p, x=p.x - shift[0], y=p.y - shift[1]))
        aligned.append(last)

        # Respond quickly to turns while smoothing out changes in wing shape.
        vx, vy = self._velocity(aligned[-3:])
        ax, ay = self._velocity(aligned)
        bx, by = self._velocity(recent)
        ux, uy = (ax + bx) / 2, (ay + by) / 2
        mx, my = (vx + ux) / 2, (vy + uy) / 2
        # Speeds are in pixels per second at a reference width of 1280.
        factor = self.fps / self.scale
        if math.hypot(mx, my) * factor < 500:
            if math.hypot(vx - ux, vy - uy) * factor >= 150:
                mx, my = ux, uy
            return (.9 * mx, .9 * my), recent

        # For fast flight keep the five-point fit unless recent movement
        # changes substantially. Limit the correction to half the difference.
        ux, uy = self._velocity(points)
        dx, dy = vx - ux, vy - uy
        disagreement = math.hypot(dx, dy) * factor
        weight = min(.5, max(0., (disagreement - 150) / 300))
        return (ux + weight * dx, uy + weight * dy), points

    def _candidates(self, birds, regions):
        regions = list(regions)
        for bird in birds:
            if bird["conf"] < self.floor:
                continue
            box = bird["bbox"]
            overlap, j = max(((compute_iou(box, other), j) for j, other in enumerate(regions)),
                             default=(0, None))
            if overlap >= .25:
                box = tuple(.6 * a + .4 * b for a, b in zip(box, regions.pop(j)))
            yield dict(bird, bbox=box, source="fused" if overlap >= .25 else "detector")
        for box in regions:
            yield dict(bbox=box, conf=0., source="motion")

    def _cost(self, history, bird):
        last = history[-1]
        step = self.index - last.frame
        dt = step / self.fps
        x, y = bbox_center(bird["bbox"])
        dx, dy = x - last.x, y - last.y
        size = max(bird["bbox"][2:])
        ratio = max(size, last.size) / max(1, min(size, last.size))
        if ratio > 3:
            return self._reject
        s = self.scale
        if len(history) == 1:
            # Allow a fast first step before direction is known.
            distance = math.hypot(dx, dy)
            gate = min(190*s, max(100*s, 3*last.size)) if dt < .09 else 60*s
        else:
            vx, vy = self._velocity(history[-3:])
            distance = math.hypot(dx - vx * step, dy - vy * step)
            speed = math.hypot(vx, vy) * self.fps
            gate = 1.4 * (max(16*s, min(52*s, last.size)) + (220*s + .3*speed) * dt)
            if dt > .09:
                distance = min(distance, math.hypot(dx, dy) + .35 * gate)
        if distance > gate:
            return self._reject
        penalty = .2 * (1 - bird["conf"])
        if bird["source"] == "motion":
            # Motion can bridge a short dropout only after two independent detector hits.
            hits = [p.frame for p in history if p.confidence >= self.floor]
            if (len(hits) < 2 or self.index - hits[-2] > .32 * self.fps
                    or self.index - hits[-1] > .16 * self.fps
                    or ratio > 2 or distance > .25 * gate):
                return self._reject
            penalty = .55
        return distance / gate + .28 * math.log(ratio) + 3 * dt + penalty

    def update(self, birds, index, regions=(), *, associations=None, gray=None):
        """Associate suppressed detector boxes and optional foreground observations."""
        if type(index) is not int or index <= self.index:
            raise ValueError("Expected increasing, nonnegative frame numbers")
        self.index = index
        self.tracks = {k: h for k, h in self.tracks.items() if index - h[-1].frame <= .5 * self.fps}
        ids = list(self.tracks)
        candidates = list(self._candidates(birds, regions))
        matches = {}
        if ids and candidates:
            cost = np.array([[self._cost(self.tracks[k], b) for b in candidates] for k in ids])
            rows, cols = linear_sum_assignment(cost)
            matches = {j: ids[i] for i, j in zip(rows, cols) if cost[i, j] < self._reject}

        visible = []
        for j, bird in enumerate(candidates):
            if j in matches:
                key = matches[j]
            elif bird["source"] == "motion":
                continue
            else:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = []
            history = self.tracks[key]
            box = bird["bbox"]
            x, y = bbox_center(box)
            size = max(box[2:])
            last = _Sighting(index, x, y, size, bird["conf"], self._patch(gray, x, y, size))
            history.append(last)
            del history[:-12]
            bird["track_id"] = key
            if associations is not None:
                associations.append(bird)

            recent = [p for p in history if index - p.frame <= .32 * self.fps]
            strong = max(p.confidence for p in recent) >= .45
            repeated = len(recent) >= 2 and index - recent[-2].frame <= .12 * self.fps
            travel = math.hypot(last.x - recent[0].x, last.y - recent[0].y)
            moving = len(recent) >= 3 and travel > max(10 * self.scale, .5 * last.size)
            if last.confidence < .60 and not (repeated and (strong or moving)):
                continue
            if len(recent) >= 3:
                (vx, vy), points = self._forecast_velocity(recent[-5:])
                lead = self.fps * self.lead_seconds
                bird["forecast"] = (last.x + vx * lead, last.y + vy * lead)
                bird["observations"] = [p.frame for p in points]
                bird["horizon"] = lead
            visible.append(bird)
        return visible

    def process(self, detector, frame):
        birds = find_birds(detector, False, frame, pilot_size=832, pilot_confidence=self.floor)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.update(suppress_overlapping(birds), self.index + 1, self.foreground(gray), gray=gray)


def vote_label(votes: dict, bird: dict) -> dict:
    name = bird["name"]
    if name not in votes:
        votes[name] = {"score": 0.0, "checks": 0, "protected": bird["protected"]}
    _, _, w, h = bird["bbox"]
    area_weight = min(2.0, max(0.35, max(w, h) / 64.0))
    species_conf = bird.get("species_conf") or bird["conf"]
    votes[name]["score"] += area_weight * species_conf
    votes[name]["checks"] += 1

    identified = [n for n in votes if n != config.UNIDENTIFIED_BIRD[0]]
    winner = max(identified or list(votes), key=lambda n: votes[n]["score"])
    protected = votes[winner]["protected"]

    checks = sum(v["checks"] for v in votes.values())
    if checks < config.LABEL_SETTLE_CHECKS:
        if winner in config.LOOKALIKES or any(v["protected"] for v in votes.values()):
            protected = True

    return {**bird, "name": winner, "protected": protected, "confirmed": checks >= config.CONFIRM_CHECKS}


def create_tracker(name: str):
    legacy = getattr(cv2, "legacy", None)
    factories = {
        "MIL": getattr(cv2, "TrackerMIL_create", None),
        "CSRT": getattr(cv2, "TrackerCSRT_create", None),
        "KCF": getattr(cv2, "TrackerKCF_create", None),
        "MOSSE": getattr(legacy, "TrackerMOSSE_create", None),
    }
    fn = factories.get(name)
    return fn() if fn is not None else None


def available_trackers() -> list:
    return [name for name in ("MIL", "CSRT", "KCF", "MOSSE") if create_tracker(name) is not None]


class Track:
    def __init__(self, number: int):
        self.number = number
        self.history = deque(maxlen=5)
        self.votes = {}
        self.tracker = None
        self.target = None

    def cost(self, bird, now: float) -> float:
        # Anchor predictions on detector hits so tracker drift cannot renew an ID.
        t, (x, y) = self.history[-1]
        elapsed = now - t
        speed_limit = 360 if len(self.history) == 1 else 180
        if len(self.history) > 1:
            start, (u, v) = self.history[0]
            x += (x - u) * elapsed / (t - start)
            y += (y - v) * elapsed / (t - start)
        distance = math.dist((x, y), bbox_center(bird["bbox"]))
        return distance if distance <= 10 + speed_limit * elapsed else 1e9


class BirdTracker:
    def __init__(self, model, is_coco: bool, every_n: int = 5, tracker_name: str = "MIL"):
        if create_tracker(tracker_name) is None:
            raise ValueError(f"Unavailable tracker: {tracker_name}")
        self.model = model
        self.is_coco = is_coco
        self.every_n = max(1, every_n)
        self.tracker_name = tracker_name
        self.motion = MotionGate() if config.MOTION_CHECK else None
        self.tracks = {}
        self.next_id = 1
        self.tiles = False
        self.source = None
        self.now = 0.0
        self.frames_since_yolo = 0

    def update(self, frame, dt: float) -> list:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive frame interval")
        self.now += dt
        self.tracks = {
            i: t for i, t in self.tracks.items()
            if self.now - t.history[-1][0] <= config.LOST_TARGET_S + 1e-9
        }
        if self.motion is not None:
            self.motion.update(frame)
        self.frames_since_yolo += 1
        needs_yolo = (
            not self.tracks
            or self.frames_since_yolo >= self.every_n
            or any(
                t.tracker is None or self.now - t.history[-1][0] + dt > config.LOST_TARGET_S
                for t in self.tracks.values()
            )
        )
        if needs_yolo:
            return self.run_yolo(frame)

        visible = []
        for track in self.tracks.values():
            ok, box = track.tracker.update(frame)
            if ok:
                visible.append({**track.target, "bbox": tuple(map(int, box)), "detected": False})
            else:
                track.tracker = None
        return visible

    def run_yolo(self, frame) -> list:
        self.frames_since_yolo = 0
        if self.tiles and self.source is not None:
            if self.motion is not None and self.motion.mask is not None and self.motion.frames > self.motion.warmup:
                birds = motion_roi_birds(self.model, self.is_coco, self.source, self.motion.mask, frame)
            else:
                birds = tiled_birds(self.model, self.is_coco, self.source)
        else:
            birds = find_birds(self.model, self.is_coco, frame)
        birds = outside_ignore_regions(birds)
        if self.motion is not None:
            birds = self.motion.keep(birds)

        previous = list(self.tracks.values())
        matches = {}
        if previous and birds:
            costs = [[track.cost(b, self.now) for b in birds] for track in previous]
            rows, cols = linear_sum_assignment(costs)
            matches = {j: previous[i] for i, j in zip(rows, cols) if costs[i][j] < 1e9}
        for track in previous:
            track.tracker = None

        visible = []
        for j, bird in enumerate(birds):
            track = matches.get(j)
            if track is None:
                track = Track(self.next_id)
                self.tracks[self.next_id] = track
                self.next_id += 1
            track.history.append((self.now, bbox_center(bird["bbox"])))
            track.target = {**vote_label(track.votes, bird), "track_id": track.number, "detected": True}
            if self.every_n > 1:
                track.tracker = create_tracker(self.tracker_name)
                track.tracker.init(frame, bird["bbox"])
            visible.append(track.target)
        return visible


def tile_starts(length: int, span: int) -> list:
    if length <= span:
        return [0]
    count = max(1, math.ceil((length - span) / (0.8 * span)))
    return [round(i * (length - span) / count) for i in range(count + 1)]


def analysis_rect(source_shape):
    """Fitted (x, y, w, h) bounds of a native frame inside the 1280x720 canvas."""
    height, width = source_shape[:2]
    scale = min(config.FRAME_WIDTH / width, config.FRAME_HEIGHT / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    return (config.FRAME_WIDTH - w) // 2, (config.FRAME_HEIGHT - h) // 2, w, h


def _mapped_bird(bird: dict, left: int, top: int, source_shape) -> dict:
    dx, dy, width, height = analysis_rect(source_shape)
    sx, sy = width / source_shape[1], height / source_shape[0]
    x, y, w, h = bird["bbox"]
    u = min(width - 1, max(0, round((left + x) * sx)))
    v = min(height - 1, max(0, round((top + y) * sy)))
    box = (
        dx + u,
        dy + v,
        min(width - u, max(1, round(w * sx))),
        min(height - v, max(1, round(h * sy))),
    )
    return {**bird, "bbox": box}


def tiled_birds(model, is_coco: bool, source) -> list:
    height, width = source.shape[:2]
    candidates = []
    for top in tile_starts(height, 720):
        for left in tile_starts(width, 1280):
            crop = source[top : top + 720, left : left + 1280]
            for bird in find_birds(model, is_coco, crop):
                candidates.append(_mapped_bird(bird, left, top, source.shape))
    return suppress_overlapping(candidates)


def motion_windows(mask, source_shape) -> list:
    """Select up to three native crops around moving regions."""
    height, width = source_shape[:2]
    sx, sy = width / mask.shape[1], height / mask.shape[0]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = sorted(map(cv2.boundingRect, contours), key=lambda box: -box[2] * box[3])
    windows = []
    for x, y, w, h in blobs:
        if w * h < 9:
            break
        if any(
            left + 16 <= x * sx and (x + w) * sx <= right - 16
            and top + 16 <= y * sy and (y + h) * sy <= bottom - 16
            for left, top, right, bottom in windows
        ):
            continue
        cw = min(width, max(320, int(w * sx * 2.5)))
        ch = min(height, max(320, int(h * sy * 2.5)))
        left = max(0, min(width - cw, int((x + w / 2.0) * sx - cw / 2.0)))
        top = max(0, min(height - ch, int((y + h / 2.0) * sy - ch / 2.0)))
        window = (left, top, left + cw, top + ch)
        if window == (0, 0, width, height) or window in windows:
            continue
        windows.append(window)
        if len(windows) == 3:
            break
    return windows


def motion_roi_birds(model, is_coco: bool, source, mask, resized_frame) -> list:
    candidates = list(find_birds(model, is_coco, resized_frame))
    x, y, w, h = analysis_rect(source.shape)
    for left, top, right, bottom in motion_windows(mask[y : y + h, x : x + w], source.shape):
        crop = source[top:bottom, left:right]
        for bird in find_birds(model, is_coco, crop):
            candidates.append(_mapped_bird(bird, left, top, source.shape))
    return suppress_overlapping(candidates)
