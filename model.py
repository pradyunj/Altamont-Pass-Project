import math
import os
from collections import deque

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import config



class MotionGate:
    """Keeps only detections that are moving. A bird that can hit a blade is flying; most false alarms
    (trees, poles, on-screen clocks, perched birds) stand still. Learns the background from recent frames."""

    def __init__(self, min_moving: float = None, warmup_frames: int = None, var_threshold: float = None):
        var_threshold = config.MOTION_VAR_THRESHOLD if var_threshold is None else var_threshold
        self.subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=var_threshold, detectShadows=False)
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
        region = self.mask[max(0, y - pad):min(height, y + h + pad), max(0, x - pad):min(width, x + w + pad)]
        if region.size == 0:
            return 0.0
        return float(np.count_nonzero(region)) / region.size

    def keep(self, birds: list) -> list:
        """Drop detections that aren't moving in the latest frame given to update()."""
        if self.mask is None or self.frames <= self.warmup:
            return birds
        return [bird for bird in birds if self.moving_share(bird["bbox"]) >= self.min_moving]

    def filter(self, frame, birds: list) -> list:
        self.update(frame)
        return self.keep(birds)


class Stabilizer:
    """Estimate small translations against a fixed, textured reference."""
    def __init__(self):
        self.reference = None
        self.rejected = 0

    def apply(self, frame):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if w > 960:
            gray = cv2.resize(gray, (960, max(1, round(960*h/w))), interpolation=cv2.INTER_AREA)
        gray = gray.astype(np.float32)
        if self.reference is None or gray.shape != self.reference.shape:
            if gray.std() > 4:
                self.reference = gray
            return frame
        (dx, dy), score = cv2.phaseCorrelate(self.reference, gray)
        dx *= w / gray.shape[1]
        dy *= h / gray.shape[0]
        if not (score >= .25 and abs(dx) <= .04*w and abs(dy) <= .04*h):
            self.rejected += 1
            return frame
        transform = np.float32([[1, 0, -dx], [0, 1, -dy]])
        return cv2.warpAffine(frame, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)


class TwoStageModel:
    """A one-class bird detector followed by a species classifier on each bird that is big enough to identify."""

    def __init__(self, detector_path: str, classifier_path: str):
        from ultralytics import YOLO
        self.detector = YOLO(detector_path)
        self.classifier = YOLO(classifier_path)
        self.names = dict(config.TAXONOMY)

    def predict(self, source, verbose=False):
        size = infer_size(source, config.DETECTOR_SIZE) if isinstance(source, np.ndarray) else config.DETECTOR_SIZE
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
    is_coco = model.names.get(config.COCO_BIRD_CLASS) == "bird"
    return model, is_coco


def square_crop(frame, x1, y1, x2, y2, pad: float = 0.15):
    side = max(x2 - x1, y2 - y1) * (1 + pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    height, width = frame.shape[:2]
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(width, cx + side / 2)), int(min(height, cy + side / 2))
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


def find_birds_two_stage(model: TwoStageModel, frame) -> list:
    boxes = model.predict(frame)[0].boxes
    if len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    species = identify(model.classifier, frame, xyxy)

    birds = []
    for (x1, y1, x2, y2), conf, (name, protected, species_conf) in zip(xyxy, confs, species):
        birds.append({"bbox": (x1, y1, x2 - x1, y2 - y1), "name": name, "protected": protected,
                      "conf": float(conf), "species_conf": species_conf})
    return birds


def infer_size(frame, max_size: int) -> int:
    side = max(frame.shape[:2])
    return min(max_size, max(320, ((side + 31) // 32) * 32))


def find_birds(model, is_coco: bool, frame, *, pilot_size=None, pilot_confidence=None) -> list:
    if pilot_confidence is not None and (pilot_size is None or not 0 < pilot_confidence < 1):
        raise ValueError("A pilot confidence needs a pilot size and a score between zero and one")
    if pilot_size is not None:
        if isinstance(model, TwoStageModel) or model.names != {0: "bird"}:
            raise ValueError("Pilot sizing requires a single-class bird detector")
        if pilot_size not in (320, 512, 640, 832):
            raise ValueError("Unsupported pilot size")
    if isinstance(model, TwoStageModel):
        return find_birds_two_stage(model, frame)
    generic = model.names == {0: "bird"}
    if generic:
        size = infer_size(frame, config.DETECTOR_SIZE) if isinstance(frame, np.ndarray) else config.DETECTOR_SIZE
        threshold = config.DETECTOR_CONFIDENCE if pilot_confidence is None else pilot_confidence
        results = model.predict(source=frame, verbose=False, imgsz=pilot_size or size, conf=threshold)
    elif is_coco:
        size = infer_size(frame, config.INFERENCE_SIZE) if isinstance(frame, np.ndarray) else config.INFERENCE_SIZE
        results = model.predict(source=frame, verbose=False, imgsz=size, conf=config.CONFIDENCE_THRESHOLD, classes=[config.COCO_BIRD_CLASS])
    else:
        size = infer_size(frame, config.INFERENCE_SIZE) if isinstance(frame, np.ndarray) else config.INFERENCE_SIZE
        results = model.predict(source=frame, verbose=False, imgsz=size, conf=min(config.CLASS_CONFIDENCE.values()))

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
    """Drop detections centred inside a region set to be ignored for this camera (clock overlay, logo, mast)."""
    regions = config.IGNORE_REGIONS if regions is None else regions
    if not regions:
        return birds
    kept = []
    for bird in birds:
        x, y, w, h = bird["bbox"]
        cx, cy = x + w / 2, y + h / 2
        if not any(rx <= cx < rx + rw and ry <= cy < ry + rh for rx, ry, rw, rh in regions):
            kept.append(bird)
    return kept


def compute_iou(box_a, box_b) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    overlap_w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_h = max(0, min(ay + ah, by + bh) - max(ay, by))
    overlap = overlap_w * overlap_h
    union = aw * ah + bw * bh - overlap
    if union <= 0:
        return 0.0
    return overlap / union


def pick_target(birds: list, last_bbox):
    if not birds:
        return None

    if last_bbox is not None:
        closest = max(birds, key=lambda b: compute_iou(last_bbox, b["bbox"]))
        if compute_iou(last_bbox, closest["bbox"]) >= config.IOU_MATCH_THRESHOLD:
            return closest

    protected = [b for b in birds if b["protected"]]
    if protected:
        return max(protected, key=lambda b: b["conf"])
    return max(birds, key=lambda b: b["conf"])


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
    settled = checks >= config.LABEL_SETTLE_CHECKS
    if not settled:
        if winner in config.LOOKALIKES or any(v["protected"] for v in votes.values()):
            protected = True

    return {**bird, "name": winner, "protected": protected, "confirmed": checks >= config.CONFIRM_CHECKS}


def create_tracker(name: str):
    if name == "MIL":
        return cv2.TrackerMIL_create()
    if name == "CSRT" and hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if name == "KCF" and hasattr(cv2, "TrackerKCF_create"):
        return cv2.TrackerKCF_create()
    if name == "MOSSE" and hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerMOSSE_create"):
        return cv2.legacy.TrackerMOSSE_create()
    return None


def available_trackers() -> list:
    return [name for name in ["MIL", "CSRT", "KCF", "MOSSE"] if create_tracker(name) is not None]


def bbox_center(bbox):
    x, y, w, h = bbox
    return x + w / 2, y + h / 2


class Track:
    def __init__(self, number):
        self.number = number
        self.history = deque(maxlen=5)
        self.votes = {}
        self.tracker = None
        self.target = None

    def cost(self, bird, now):
        # Only detector observations anchor the prediction; tracker drift
        # must not renew an identity or confirm a species.
        t, (x, y) = self.history[-1]
        elapsed = now - t
        speed_limit = 360 if len(self.history) == 1 else 180
        if len(self.history) > 1:
            start, (u, v) = self.history[0]
            x += (x - u) * elapsed / (t - start)
            y += (y - v) * elapsed / (t - start)
        distance = math.dist((x, y), bbox_center(bird["bbox"]))
        # Provisional pixel gates for the 1280x720 working image.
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

    def update(self, frame, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive frame interval")
        self.now += dt
        self.tracks = {i: t for i, t in self.tracks.items()
                       if self.now - t.history[-1][0] <= config.LOST_TARGET_S + 1e-9}
        if self.motion is not None:
            self.motion.update(frame)
        self.frames_since_yolo += 1
        if (not self.tracks or self.frames_since_yolo >= self.every_n
                or any(t.tracker is None or self.now - t.history[-1][0] + dt > config.LOST_TARGET_S
                       for t in self.tracks.values())):
            return self.run_yolo(frame)

        visible = []
        for track in self.tracks.values():
            ok, box = track.tracker.update(frame)
            if ok:
                visible.append(dict(track.target, bbox=tuple(map(int, box)), detected=False))
            else:
                track.tracker = None
        return visible

    def run_yolo(self, frame):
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
            track.target = dict(vote_label(track.votes, bird), track_id=track.number, detected=True)
            if self.every_n > 1:
                track.tracker = create_tracker(self.tracker_name)
                track.tracker.init(frame, bird["bbox"])
            visible.append(track.target)
        return visible


def tile_starts(length, span):
    count = max(1, math.ceil((length - span) / (.8 * span)))
    if length <= span:
        return [0]
    return [round(i * (length - span) / count) for i in range(count + 1)]


def analysis_rect(source_shape):
    """Image bounds (x, y, w, h) after fitting a native frame into the analysis canvas."""
    height, width = source_shape[:2]
    scale = min(config.FRAME_WIDTH / width, config.FRAME_HEIGHT / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    return (config.FRAME_WIDTH-w)//2, (config.FRAME_HEIGHT-h)//2, w, h


def _mapped_bird(bird, left, top, source_shape):
    dx, dy, width, height = analysis_rect(source_shape)
    sx, sy = width / source_shape[1], height / source_shape[0]
    x, y, w, h = bird["bbox"]
    u = min(width-1, max(0, round((left+x)*sx)))
    v = min(height-1, max(0, round((top+y)*sy)))
    box = (dx+u, dy+v, min(width-u, max(1, round(w*sx))),
           min(height-v, max(1, round(h*sy))))
    return dict(bird, bbox=box)


def tiled_birds(model, is_coco, source):
    """Classify before downsampling and merge overlapping tile detections."""
    height, width = source.shape[:2]
    candidates = []
    for top in tile_starts(height, 720):
        for left in tile_starts(width, 1280):
            crop = source[top:top+720, left:left+1280]
            for bird in find_birds(model, is_coco, crop):
                candidates.append(_mapped_bird(bird, left, top, source.shape))
    kept = []
    for bird in sorted(candidates, key=lambda b: -b["conf"]):
        if all(compute_iou(bird["bbox"], b["bbox"]) < .45 for b in kept):
            kept.append(bird)
    return kept


def motion_windows(mask, source_shape):
    """Choose up to three native crops, skipping motion already well inside a crop."""
    height, width = source_shape[:2]
    sx, sy = width / mask.shape[1], height / mask.shape[0]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = sorted(map(cv2.boundingRect, contours), key=lambda box: -box[2] * box[3])
    windows = []
    for x, y, w, h in blobs:
        if w * h < 9:
            break
        if any(left + 16 <= x*sx and (x+w)*sx <= right - 16
               and top + 16 <= y*sy and (y+h)*sy <= bottom - 16
               for left, top, right, bottom in windows):
            continue
        cw = min(width, max(320, int(w * sx * 2.5)))
        ch = min(height, max(320, int(h * sy * 2.5)))
        left = max(0, min(width - cw, int((x + w/2) * sx - cw/2)))
        top = max(0, min(height - ch, int((y + h/2) * sy - ch/2)))
        window = left, top, left + cw, top + ch
        if window == (0, 0, width, height) or window in windows:
            continue
        windows.append(window)
        if len(windows) == 3:
            break
    return windows


def motion_roi_birds(model, is_coco, source, mask, resized_frame):
    """Run full-frame detection plus native crops around moving objects."""
    candidates = list(find_birds(model, is_coco, resized_frame))
    x, y, w, h = analysis_rect(source.shape)
    for left, top, right, bottom in motion_windows(mask[y:y+h, x:x+w], source.shape):
        crop = source[top:bottom, left:right]
        for bird in find_birds(model, is_coco, crop):
            candidates.append(_mapped_bird(bird, left, top, source.shape))

    kept = []
    for bird in sorted(candidates, key=lambda b: -b["conf"]):
        if all(compute_iou(bird["bbox"], b["bbox"]) < 0.45 for b in kept):
            kept.append(bird)
    return kept
