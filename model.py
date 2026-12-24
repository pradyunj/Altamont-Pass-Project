import math
import os
from collections import deque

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
