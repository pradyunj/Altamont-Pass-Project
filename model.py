import math
import os
from collections import deque
from dataclasses import dataclass, field, replace
from statistics import median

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


@dataclass(frozen=True)
class FlightScale:
    """Pinhole approximation for a fixed, rectilinear camera with square pixels.

    size_cm is the assumed physical length corresponding to the median longer
    box side in the image plane. It need not equal a bird's full wingspan.
    """
    width: int
    height: int
    focal_px: float
    size_cm: float = None
    depth_m: float = None

    @classmethod
    def camera(cls, width, height, *, size_cm=None, depth_m=None, hfov_deg=None, reference=None):
        if (hfov_deg is None) == (reference is None):
            raise ValueError("Provide either a horizontal field of view or a reference object")
        if reference is not None:
            # A front-facing reference at known optical depth, at this resolution.
            cm, meters, pixels = reference
            if not all(math.isfinite(x) and x > 0 for x in reference) or pixels > width:
                raise ValueError("Expected positive reference width (cm), depth (m) and visible width (px)")
            focal = pixels * meters * 100 / cm
        else:
            if not 0 < hfov_deg < 180:
                raise ValueError("Horizontal field of view must be between 0 and 180 degrees")
            focal = width / (2 * math.tan(math.radians(hfov_deg) / 2))
        return cls(width, height, focal, size_cm, depth_m)

    def __post_init__(self):
        if (self.size_cm is None) == (self.depth_m is None):
            raise ValueError("Provide either an assumed bird size or a known plane depth")
        size = self.size_cm if self.size_cm is not None else self.depth_m
        if not all(math.isfinite(v) and v > 0 for v in (self.width, self.height, self.focal_px, size)):
            raise ValueError("Frame dimensions, focal length and scale must be positive and finite")

    def position(self, center, span_px):
        # Slant range and optical-axis depth differ near the image edges.
        if not math.isfinite(span_px) or span_px <= 0:
            raise ValueError("Expected a positive apparent size")
        meters_per_px = self.depth_m / self.focal_px if self.depth_m else self.size_cm / (100 * span_px)
        depth = meters_per_px * self.focal_px
        x, y = center
        radius = math.hypot(x-self.width/2, y-self.height/2)
        return meters_per_px, depth, math.hypot(depth, radius*meters_per_px)


class FlightMeasurements:
    """Read-only measurement of displayed tracks in video time, independent of association."""

    def __init__(self, camera):
        self.camera = camera
        self.histories = {}
        self.last_time = None

    def measure(self, time_s, birds):
        if not math.isfinite(time_s) or time_s < 0 or (self.last_time is not None and time_s <= self.last_time):
            raise ValueError("Expected one update per frame with increasing source times")
        self.last_time = time_s
        self.histories = {key: h for key, h in self.histories.items() if time_s-h[-1][0] <= .12+1e-9}
        return [self._estimate(time_s, bird) for bird in birds]

    def _estimate(self, t, bird):
        cam = self.camera
        key = bird["track_id"]
        x, y, w, h = bird["bbox"]
        if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
            raise ValueError("Invalid bird box")
        if min(x, y, cam.width-x-w, cam.height-y-h) <= 1 or max(w, h) < 8:
            self.histories.pop(key, None)
            return dict(scale_status="edge or tiny box")
        cx, cy = bbox_center(bird["bbox"])
        history = self.histories.setdefault(key, deque(maxlen=48))
        history.append((t, cx, cy, max(w, h)))
        while t-history[0][0] > .40+1e-9:
            history.popleft()
        if len(history) < 3 or t-history[0][0] < .08-1e-9:
            return dict(scale_status="collecting observations")

        spans = [p[3] for p in history]
        size = median(spans)
        scatter = median(abs(s-size) for s in spans)/size
        result = dict(span_px=size, span_mad_fraction=scatter)
        if cam.size_cm and scatter > .25:
            return dict(result, scale_status="unstable apparent size")
        status = "assumed bird size" if cam.size_cm else "known depth"
        if cam.size_cm and max(spans)/min(spans) > 1.75:
            status += " (variable silhouette)"
        scale, depth, distance = cam.position((cx, cy), size)
        result.update(scale_status=status, meters_per_px=scale, depth_m=depth, range_m=distance)

        # Robust signed slopes of observed centers, never the predicted endpoint.
        recent = [p for p in history if t-p[0] <= .20+1e-9]
        if len(recent) >= 3 and t-recent[0][0] >= .08-1e-9:
            pairs = [(a, b) for j, b in enumerate(recent) for a in recent[:j]
                     if b[0]-a[0] >= .04-1e-9]
            vx, vy = (median((b[k]-a[k])/(b[0]-a[0]) for a, b in pairs) for k in (1, 2))
            result["plane_speed_mps"] = math.hypot(vx, vy)*scale

        if "forecast" in bird:
            def offset(point):
                if not all(map(math.isfinite, point)):
                    raise ValueError("Invalid forecast coordinates")
                return ((point[0]-cx)*scale, (point[1]-cy)*scale)
            dx, dy = offset(bird["forecast"])
            result.update(forecast_right_m=dx, forecast_down_m=dy, forecast_net_m=math.hypot(dx, dy))
            if "forecast_path" in bird:
                result["offsets_m"] = [offset(pt) for pt in bird["forecast_path"]]
        return result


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
class _Evidence:
    detector: float
    presence: float
    moving: float
    quality: float
    shape: tuple
    body: tuple
    velocity: tuple
    correction: tuple


class DaboisFlight:
    """Per-video patch classifier, localizer and 0.20 s trajectory models."""

    checksum = "fec3be013a5433b9b2661c3bb9b9329383f2f8f44a6f8ab34671ad8845300676"
    endpoint_checksum = "471b9d239dbd02509293093e9d79f80b4d0a419b581513e1dfdf90b61dd32256"
    patch_checksum = "218f611fa83154b3393acf67efcbc3eddb9baf47fc20e578d1cbdfa59e3e99f8"
    previous_checksum = "76aa3bd443ea8f98a6ac90925ef465786ac72e49ebcd9ff498a6df609873413b"
    residual = None
    trajectory = None
    path_heads = None

    def __init__(self, path):
        import hashlib
        import io
        from pathlib import Path

        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() not in (self.checksum, self.endpoint_checksum,
                                               self.patch_checksum, self.previous_checksum):
            raise ValueError("Unexpected daboisv1 flight weights")
        import torch
        from torch import nn

        params = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        layers = []
        # Batch normalization was folded into these layers at export.
        for a, b, stride in [(6, 16, 2), (16, 32, 2), (32, 32, 1), (32, 48, 2), (48, 48, 1)]:
            layers.extend([nn.Conv2d(a, b, 3, stride, 1), nn.SiLU()])
        layers.extend([nn.Flatten(), nn.Linear(1200, 96), nn.SiLU(), nn.Linear(96, 13)])
        self.chips = nn.Sequential(*layers).eval().to(memory_format=torch.channels_last)
        self.chips.load_state_dict(params["chips"])
        self.residual = params.get("residual")
        self.path_heads = params.get("path_heads")
        self.trajectory = params.get("trajectory", self.path_heads)
        self.centers = [t.numpy() for t in params["centers"]]
        self.motion = [t.numpy() for t in params["motion"]]
        self.frames = deque(maxlen=8)
        self.blurred = deque(maxlen=8)

    def _regions(self, gray, scale):
        """Rank small local changes. A global change alone cannot propose birds."""
        self.frames.append(gray)
        now = cv2.GaussianBlur(gray, (3, 3), 0)
        self.blurred.append(now)
        if len(self.frames) < 3:
            return []
        dist = cv2.absdiff(now, self.blurred[-3])
        for lag in (4, 7):
            if len(self.frames) > lag:
                dist = cv2.min(dist, cv2.absdiff(now, self.blurred[-1-lag]))
        mask = cv2.threshold(dist, 16, 255, cv2.THRESH_BINARY)[1]
        if cv2.countNonZero(mask) > .05 * gray.size:
            return []
        side = 2 * round(2 * scale) + 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))
        ranked = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = box = cv2.boundingRect(contour)
            if min(w, h) < 3*scale or max(w, h) > 7*min(w, h) or not 5*scale <= max(w, h) <= 184*scale:
                continue
            area = cv2.contourArea(contour)
            if area < max(10*scale*scale, w*h*.085):
                continue
            contrast = cv2.mean(dist[y:y+h, x:x+w])[0]
            strength = (contrast - 6) * math.sqrt(area)
            if strength > 20 * scale:
                ranked.append((strength, box))
        return [box for _, box in sorted(ranked, reverse=True)[:9]]

    def _score(self, boxes, scale):
        """Sample at native resolution around each proposal, using only current and past pixels."""
        import torch

        frames = [self.frames[-min(len(self.frames), lag+1)] for lag in (0, 1, 2, 4, 7)]
        patches = np.empty((len(boxes), 5, 40, 40), np.uint8)
        origins = np.empty((len(boxes), 3), np.float32)
        for i, (x, y, w, h) in enumerate(boxes):
            cx, cy = x + w/2, y + h/2
            size = max(12*scale, w, h)
            origins[i] = cx, cy, size
            a = 2.2 * size / 40
            matrix = np.float32([[a, 0, cx - 19.5*a], [0, a, cy - 19.5*a]])
            for j, frame in enumerate(frames):
                cv2.warpAffine(frame, matrix, (40, 40), dst=patches[i, j],
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        with torch.inference_mode():
            pixels = torch.from_numpy(patches).float()
            current = pixels[:, :1]
            diff = current - pixels[:, 1:]
            features = torch.cat([current - current.mean((2, 3), True), diff, diff[:, 1:].abs().amin(1, True)], 1)
            inputs = (features / 48).clamp(-3.5, 3.5).contiguous(memory_format=torch.channels_last)
            raw = self.chips(inputs).numpy()
        center, size = origins[:, :2], origins[:, 2:]
        scores = 1 / (1 + np.exp(-np.clip(raw[:, [0, 5, 6]], -30, 30)))
        xy = center + raw[:, 1:3] * size * .16
        wh = size * np.exp(np.clip(raw[:, 3:5]*.38 - .32, -2., .8))
        body = center + raw[:, 7:9] * (size * .16)
        velocity = raw[:, 9:11] * (size * .45)
        correction = raw[:, 11:13] * (size * .15)
        return np.column_stack((scores, xy - wh/2, wh, body, velocity, correction)).tolist()

    @staticmethod
    def _blend(a, b, weight):
        return tuple(p + weight*(q-p) for p, q in zip(a, b))

    def candidates(self, birds, gray, scale):
        motion = self._regions(gray, scale)
        strong = [b for b in birds if b["conf"] >= .20 and min(b["bbox"][2:]) >= 2]
        weak = [b for b in birds if .02 <= b["conf"] < .20 and min(b["bbox"][2:]) >= 2]
        boxes = motion + [b["bbox"] for b in strong]
        if not boxes:
            return []
        scored = self._score(boxes, scale)
        proposals = []
        for (x, y, w, h), row in zip(motion, scored):
            p, moving, quality = row[:3]
            if p >= .40 and quality >= .27:
                geom = x-.45-.02*w, y-.45-.02*h, 1.04*w, 1.04*h
                proposals.append((self._blend(geom, row[3:7], .70), row))

        candidates = []

        def add(box, evidence, source, conf, extra):
            x, y, w, h = box
            height, width = gray.shape
            left, top = max(0., x), max(0., y)
            w, h = min(x+w, width)-left, min(y+h, height)-top
            if min(w, h) < 2:
                return
            p, moving, quality = evidence
            value = conf
            if source == "temporal":
                # Subthreshold YOLO results can corroborate a patch, never start a track on their own.
                conf = max((b["conf"] for b in weak if compute_iou(box, b["bbox"]) >= .25), default=0.)
                value = p
            features = _Evidence(conf, p, moving, quality, (w, h), tuple(extra[:2]),
                                 tuple(extra[2:4]), tuple(extra[4:]))
            candidates.append(dict(bbox=(left, top, w, h), conf=value, source=source, evidence=features))

        for bird, row in zip(strong, scored[len(motion):]):
            x, y, w, h = bird["bbox"]
            p, moving, quality = row[:3]
            geom = x+.45-.007*w, y+.45-.007*h, 1.014*w, 1.014*h
            box = self._blend(geom, row[3:7], .34 if moving >= .25 and quality >= .35 else .068)
            overlap, j = max(((compute_iou(box, b), j) for j, (b, _) in enumerate(proposals)), default=(0, None))
            extra = row[7:]
            if overlap >= .20:
                other, pred = proposals.pop(j)
                weight = .40 if pred[2] >= .48 else .20
                box = self._blend(box, other, weight)
                extra = self._blend(extra, pred[7:], weight)
                p, moving, quality = map(max, zip(row[:3], pred[:3]))
            add(box, (p, moving, quality), "fused" if overlap >= .20 else "detector", bird["conf"], extra)
        for box, row in proposals:
            if row[0] >= .56 and row[1] >= .20 and row[2] >= .34:
                add(box, row[:3], "temporal", 0., row[7:])
        kept = []
        for b in sorted(candidates, key=lambda b: -(b["evidence"].detector + .1*b["evidence"].presence)):
            if all(compute_iou(b["bbox"], a["bbox"]) < .34 for a in kept):
                kept.append(b)
        return kept

    def visible(self, history, fps, scale):
        """Allow rapid confirmation from YOLO. Independent tiny proposals require sustained travel."""
        last = history[-1]
        score = last.evidence.detector
        if score >= .63:
            return True
        if len(history) < 2 or last.frame - history[-2].frame > .12 * fps:
            return False
        best = max(p.evidence.detector for p in history)
        if score >= .20 and best >= (.57 if last.size < 32*scale else .45):
            return True
        if len(history) < 3 or last.frame - history[-3].frame > .20 * fps:
            return False
        recent = history[-5:]
        span = last.frame - recent[0].frame
        distance = math.hypot(last.x-recent[0].x, last.y-recent[0].y)
        size = sum(p.size for p in recent) / len(recent)
        if distance < max(9*scale, .48*size):
            return False
        anchors = [p for p in history if p.evidence.detector >= .20]
        supported = len(anchors) >= 2 and best >= .40
        if supported and score >= .20:
            return True
        height, width = self.frames[-1].shape
        if min(last.x, last.y, width-last.x, height-last.y) < max(12*scale, .55*size):
            return False
        ev = last.evidence
        if supported and last.frame - anchors[-1].frame <= .16*fps:
            if ev.presence > .68 and ev.quality > .36 and ev.moving > .25:
                return True
        count = len(recent)
        motion = sum(p.evidence.moving for p in recent) / count
        presence = sum(p.evidence.presence for p in recent) / count
        quality = sum(p.evidence.quality for p in recent) / count
        corroborated = sum(p.evidence.detector >= .02 for p in recent) >= 3
        if (corroborated and last.frame - history[-3].frame <= .16*fps
                and motion >= .60 and quality >= .52 and presence >= .85 and distance >= max(13*scale, .6*size)):
            return True
        tiny = (count >= 4 and size <= 30*scale and last.size <= 43.5*scale
                and distance <= 1.24*size*span*25/fps)
        return (tiny or best >= .52) and motion >= .54 and presence >= .86 and quality >= .55

    @staticmethod
    def _residual(weights, inputs):
        # Evaluate the five small regression heads together. Each votes for a correction
        # to the least-squares projection in canonical left/right coordinates.
        z = np.clip(inputs, -4., 4.)
        for layer in (0, 2, 4):
            z = np.einsum("...ij,...j->...i", weights[layer], z) + weights[layer+1]
            if layer < 4:
                z = z / (1 + np.exp(-np.clip(z, -50., 50.)))
        return np.clip(z, -1.8, 1.8).mean(axis=0)

    @staticmethod
    def confirmed(history, gap, fps):
        """Require corroboration at track birth or after a long absence."""
        if gap <= .24*fps:
            return True
        evidence = [p.evidence for p in history[-5:]]
        if evidence[-1].detector >= .70:
            return True
        scores = [p.detector for p in evidence]
        quality = [p.quality for p in evidence]
        if max(quality) > .20 and (max(scores) >= .58 or sum(s >= .20 for s in scores) >= 3):
            return True
        n = len(evidence)
        if n == 5 and min(scores) >= .20 and max(p.presence for p in evidence) > .04:
            return True
        if n < 4:
            return False
        if sum(quality) >= .635*n and sum(p.moving for p in evidence) >= .74*n:
            return True
        # A small bird can cross the scene without a strong single-frame detection.
        return (all(p.presence > .80 and p.moving > .60 for p in evidence[-4:])
                and max(quality[-4:]) > .74)

    @staticmethod
    def _ensemble(layers, patches, features):
        """Run the independent patch networks together, one convolution group each."""
        import torch
        from torch.nn import functional as F

        groups = layers[-1][0].shape[0]
        with torch.inference_mode():
            z = torch.from_numpy(patches).unsqueeze(0)
            for i, (weights, bias) in enumerate(layers[:4]):
                z = F.silu(F.conv2d(z, weights, bias, stride=2 if i < 3 else 1, padding=1, groups=groups))
            z = z.reshape(groups, -1)
            for i, (weights, bias) in enumerate(layers[4:]):
                z = torch.bmm(weights, z.unsqueeze(-1)).squeeze(-1) + bias
                if i < 3:
                    z = F.silu(z)
                if i == 0:
                    values = torch.tensor(features, dtype=z.dtype)
                    z = torch.cat((values.expand(groups, -1), z), dim=1)
            return z.numpy()

    def _flight_patches(self, center, step, side):
        """Compare aligned patches against the same location at other times."""
        def crop(lag, xy, size):
            tile = cv2.getRectSubPix(self.frames[-1-lag], (size, size), tuple(xy))
            return cv2.resize(tile, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)

        wide, near, common = [], [], []
        for lag in range(7, -1, -1):
            xy = center - lag*step
            size = max(24, round(side*2.6))
            wide.append(crop(lag, xy, size) - crop(7 if lag < 4 else 0, xy, size))
            if lag < 4:
                size = max(18, round(side*2))
                now = crop(lag, xy, size)
                first = now - crop(7, xy, size)
                second = now - crop(3 if lag < 2 else 0, xy, size)
                near.append(first)
                # Keep changes supported by both comparison frames.
                common.append(np.sign(first)*np.minimum(abs(first), abs(second))*(first*second > 0))
        x = np.stack(wide + near + common)
        x = (x-x.mean((1, 2), keepdims=True))/(x.std((1, 2), keepdims=True)+10)
        return x.clip(-5, 5)

    @staticmethod
    def _visible_center(projected, wh, bounds):
        """Predict the visible box center for partial exits. Preserve complete exits."""
        left, right = projected-wh/2, projected+wh/2
        if np.all(right > 0) and np.all(left < bounds):
            return (np.maximum(left, 0) + np.minimum(right, bounds))/2
        return projected

    def _trajectory_endpoint(self, features, body, xy, wh, v, unit, sign, base, fps, scale,
                             *, estimates=None):
        """Estimate an endpoint, plus intermediate positions when the weights support them."""
        step = v*(25/fps)
        center = body.mean(axis=0) + 1.5*step
        span = np.clip(wh.max(axis=1).mean(), 14., 96.)
        x = self._flight_patches(center*scale, step*scale, span*scale)
        if sign[0] < 0:
            x = x[:, :, ::-1]
        patches = [x[:8]]*4 + [x[8:]]*3
        if self.path_heads is None:
            offset = self._ensemble(self.trajectory, np.concatenate(patches), features)*sign*unit
            wide = base + offset[:4].mean(axis=0)
            near = xy[-1] + 5*v + offset[4:].mean(axis=0)
            return (wide+near)/2

        # Reuse the wide views for three motion models trained with perturbed
        # crop alignment. Each network outputs five positions in video time.
        speed = math.hypot(*v)
        values = np.tile(features, (10, 1))
        values[7:, :7] = np.clip(np.r_[v*sign/25, v*sign/max(4., speed),
                                      speed/span, span/45, speed/25], -3, 3)
        z = self._ensemble(self.path_heads, np.concatenate(patches + [x[:8]]*3), values)
        delta = z.reshape(10, 5, 2)*sign
        steps = np.arange(1, 6)[:, None]
        wide = xy[-1] + (base-xy[-1])*(steps/5) + delta[:4].mean(axis=0)*unit
        near = xy[-1] + v*steps + delta[4:7].mean(axis=0)*unit
        path = (wide+near)/2
        drift = center + v*steps + delta[7:].mean(axis=0)*np.clip(.62*span+.65*speed, 14., 90.)
        if estimates is not None:
            estimates.extend([path, drift])
        return path[-1]

    @staticmethod
    def _refine_path(path, drift, start, forecast, velocity, span):
        """Correct lateral drift more than forward travel, then join the path to the endpoint."""
        speed = math.hypot(*velocity)
        direction = velocity/speed
        delta = drift[-1]-forecast
        lateral = delta - .5*direction*(delta @ direction)
        strength = (2/3)*np.clip((span-24)/26, 0., 1.)
        result = forecast + strength*lateral + np.clip((span-40)/20, 0., .22)*(path[-1]-forecast)

        # Correct systematic undershoot in slow starts and fast passes.
        distance = math.dist(start, result)
        lift = 6*np.clip((12-speed)/5, 0., 1.)*np.clip((distance-16)/10, 0., 1.)
        result += (result-start)*(lift/max(1., distance))
        result += direction*np.clip((speed-15)*.25, 0., 8.)
        return result

    @staticmethod
    def _join_path(path, drift, endpoint):
        # Favor direct short-term estimates early. Increase the endpoint
        # correction smoothly until the last waypoint matches the forecast.
        combined = (path+drift)*.5
        return combined + (endpoint-combined[-1])*(np.arange(1, 6)[:, None]/5)**2

    @staticmethod
    def _flight_features(points, times, xy, wh, body, flow, forecast, scale):
        def velocity(pos):
            t = times[-len(pos):]
            dt = t - t.mean()
            return dt @ pos / (dt @ dt)

        v = velocity(body)
        rate = math.hypot(*v)
        side = np.clip(wh.max(axis=1).mean(), 12., 110.)
        unit = np.clip(.54*side + .65*rate, 15., 70.)
        # Reflect leftward flight in both the pixels and the numerical features.
        sign = np.array([-1. if v[0] < 0 else 1., 1.])
        feat = [v*sign/30, v*sign/max(rate, 4.), [rate/side, side/45, rate/25],
                (forecast-xy[-1]-5*v)*sign/unit]
        for pos in (body, xy+flow):
            for n in (2, 3, 4):
                feat.append((velocity(pos[-n:])-v)*sign*5/unit)
        estimates = np.array([p.evidence.velocity for p in points])/scale
        change = np.array([p.evidence.correction for p in points])/scale
        feat.extend([(wh/side-.7).ravel(), ((body-xy)*sign*10/side).ravel(),
                     ((estimates-v)*sign*2/side).ravel(), (change*sign*8/side).ravel(),
                     np.array([(p.evidence.moving, p.evidence.quality) for p in points]).ravel()-.5])
        return np.concatenate(feat).clip(-3, 3), v, unit, sign

    def _visual_delta(self, points, features, unit, sign):
        chips = []
        for p in points:
            r = int(.08*len(p.patch))
            crop = p.patch[r:-r, r:-r] if r else p.patch
            chips.append(cv2.resize(crop, (32, 32)))
        x = np.asarray(chips, dtype=np.float32)
        x = (x-x.mean((1, 2), keepdims=True))/(x.std((1, 2), keepdims=True)+12)
        if sign[0] < 0:
            x = x[:, :, ::-1].copy()
        patches = np.tile(x, (5, 1, 1))
        return self._ensemble(self.residual, patches, features).mean(0)*sign*unit

    def predict(self, points, fps, scale, flow_offset, *, waypoints=None):
        """Two complementary fits: registered centers and learned body motion."""
        # Work in 1280-wide, 25 Hz reference units. Gaps use elapsed video time.
        last = points[-1]
        times = np.array([(p.frame-last.frame)*25/fps for p in points])
        dt = times - times.mean()
        slope = dt / (dt @ dt)
        xy = np.array([(p.x, p.y) for p in points]) / scale
        wh = np.array([p.evidence.shape for p in points]) / scale
        body = np.array([p.evidence.body for p in points]) / scale
        flow = np.zeros_like(xy)
        for i, p in enumerate(points[:-1]):
            delta = flow_offset(p.patch, last.patch)
            if delta is not None:
                flow[i] = -np.asarray(delta)/scale
        span = max(10., wh.max(1).mean())
        side = np.clip(span, 12., 90.)
        speed = np.linalg.norm(slope @ xy)

        def fit(pos, visual):
            v = slope @ pos
            rate = math.hypot(*v)
            sign = np.array([-1 if v[0] < 0 else 1, 1])
            steps = np.diff(pos, axis=0) / np.diff(times)[:, None]
            dv = (steps-v)*sign / (.16*side + .08*rate)
            inputs = [v*sign/32, [rate/side], v*sign/max(6, rate), [side/50], (wh/side-.7).ravel(), dv.ravel()]
            weights = self.centers
            if visual:
                weights = self.motion
                change = np.array([p.evidence.correction for p in points]) / scale
                velocity = np.array([p.evidence.velocity for p in points]) / scale
                moving = np.array([p.evidence.moving for p in points])
                inputs.extend([(8*(xy-body)*sign/span).ravel(), (7*change*sign/span).ravel(),
                               2*(moving-.6), ((velocity-v)*sign/(.35*span)).ravel()])
            unit = np.clip(.6*side + .75*rate, 15., 75.)
            delta = self._residual(weights, np.concatenate(inputs)) * unit * sign
            if visual:
                return pos[-1] + 5*v + delta
            gain = np.clip((rate-2)/5, 0., 1.)
            return pos[-1] + (5*v + gain*delta)*(.35 + .65*gain)

        registered = xy + .9*flow if speed < 4.5 else .75*body + .25*(xy+flow)
        forecast = fit(registered, False)
        if speed > 2:
            visual = fit(.75*body + .25*xy, True)
            forecast += .5*min(1., (speed-2)/3)*(visual-forecast)
        # Brake near a landing when the latest registered position barely moved.
        step = np.linalg.norm(xy[-1] - xy[-2] - flow[-2]) / (-times[-2])
        if speed < 20 and step < 4:
            forecast = xy[-1] + (forecast-xy[-1])*(.35 + .65*step/4)
        travel = math.dist(forecast, xy[-1])
        # Motion below a body length can come from wing and box jitter.
        # Phase in the correction over the next body length at the reference scale.
        extent = np.clip(span, 14., 80.)
        onset = max(16., extent)
        if travel <= 16 or (self.residual is None and self.trajectory is None):
            return tuple(float(x) for x in forecast*scale)
        base = forecast.copy()
        features, velocity, unit, sign = self._flight_features(points, times, xy, wh, body, flow, base, scale)
        if self.residual is not None and travel > onset and all(p.patch is not None for p in points):
            weight = .8*min(1., (travel-onset)/extent)
            forecast += weight*self._visual_delta(points, features, unit, sign)

        # Use the eight-frame model only for moving birds and continuous footage.
        # This branch changes neither association nor the decision to start a track.
        distance = math.dist(forecast, xy[-1])
        if (self.trajectory is not None and distance > 16 and len(self.frames) == 8
                and 24 <= fps <= 30 and points[-1].frame - points[0].frame == 3
                and math.hypot(*velocity) > .65):
            estimates = []
            endpoint = self._trajectory_endpoint(features, body, xy, wh, velocity, unit, sign,
                                                 base, fps, scale, estimates=estimates)
            # Large birds benefit more from the local patch fit.
            weight = min(1., (distance-16)/24)*min(1., (40/min(span, 96.))**2)
            forecast += weight*(endpoint-forecast)
            bounds = np.array(self.frames[-1].shape[::-1])/scale
            if estimates:
                forecast = self._refine_path(*estimates, xy[-1], forecast, velocity, span)
            forecast = self._visible_center(forecast, wh[-1], bounds)
            if estimates and waypoints is not None:
                path = self._join_path(*estimates, forecast)
                waypoints.extend(tuple(map(float, pt*scale)) for pt in path[:-1])
                waypoints.append(tuple(map(float, forecast*scale)))
        return tuple(float(x) for x in forecast*scale)


@dataclass(frozen=True)
class _Sighting:
    frame: int
    x: float
    y: float
    size: float
    confidence: float
    patch: np.ndarray = field(default=None, repr=False, compare=False)
    evidence: _Evidence = None


class DaboisTracker:
    """Causal daboisv1 tracker. One instance per constant-rate video, in source pixels."""

    floor = 0.20
    lead_seconds = 0.20
    _reject = 1e6

    def __init__(self, fps, width=1280, *, flight=None):
        if not math.isfinite(fps) or fps <= 0 or width <= 0:
            raise ValueError("Expected a positive frame rate and width")
        self.fps = fps
        self.scale = width / 1280
        self.flight = flight
        self.last_visible = {}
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
        if self.flight is not None:
            if bird["source"] == "temporal":
                p = bird["evidence"].presence
                if len(history) >= 2 and p < .84:
                    if math.hypot(dx-vx*step, dy-vy*step) > max(24*s, 1.1*last.size):
                        return self._reject
                penalty += .32 + .15*(1-p)
            if len(history) < 2:
                penalty += .12
        return distance / gate + .28 * math.log(ratio) + 3 * dt + penalty

    def update(self, birds, index, regions=(), *, associations=None, gray=None):
        """Associate suppressed detector boxes and optional foreground observations."""
        if type(index) is not int or index <= self.index:
            raise ValueError("Expected increasing, nonnegative frame numbers")
        if self.flight is None:
            candidates = list(self._candidates(birds, regions))
        else:
            if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
                raise ValueError("Flight inference requires an 8-bit grayscale image")
            if self.index + 1 != index or (self.flight.frames and self.flight.frames[-1].shape != gray.shape):
                self.flight.frames.clear()
                self.flight.blurred.clear()
            candidates = self.flight.candidates(birds, gray, self.scale)
        self.index = index
        self.tracks = {k: h for k, h in self.tracks.items() if index - h[-1].frame <= .5 * self.fps}
        self.last_visible = {k: i for k, i in self.last_visible.items() if k in self.tracks}
        ids = list(self.tracks)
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
            last = _Sighting(index, x, y, size, bird["conf"], self._patch(gray, x, y, size),
                             bird.pop("evidence", None))
            history.append(last)
            del history[:-12]
            bird["track_id"] = key
            if associations is not None:
                associations.append(bird)

            recent = [p for p in history if index - p.frame <= .32 * self.fps]
            if self.flight is not None:
                if not self.flight.visible(recent, self.fps, self.scale):
                    continue
                gap = index - self.last_visible.get(key, -math.inf)
                if not self.flight.confirmed(recent, gap, self.fps):
                    continue
                self.last_visible[key] = index
            else:
                strong = max(p.confidence for p in recent) >= .45
                repeated = len(recent) >= 2 and index - recent[-2].frame <= .12 * self.fps
                travel = math.hypot(last.x - recent[0].x, last.y - recent[0].y)
                moving = len(recent) >= 3 and travel > max(10 * self.scale, .5 * last.size)
                if last.confidence < .60 and not (repeated and (strong or moving)):
                    continue
            if len(recent) >= 3:
                lead = self.fps * self.lead_seconds
                if self.flight is not None and len(recent) >= 4:
                    points = recent[-4:]
                    path = []
                    bird["forecast"] = self.flight.predict(points, self.fps, self.scale,
                                                           self._flow_offset, waypoints=path)
                    if path:
                        bird["forecast_path"] = tuple(path)
                else:
                    (vx, vy), points = self._forecast_velocity(recent[-5:])
                    bird["forecast"] = (last.x + vx * lead, last.y + vy * lead)
                bird["observations"] = [p.frame for p in points]
                bird["horizon"] = lead
            visible.append(bird)
        return visible

    def process(self, detector, frame):
        minimum = .02 if self.flight is not None else self.floor
        birds = find_birds(detector, False, frame, pilot_size=832, pilot_confidence=minimum)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        regions = () if self.flight is not None else self.foreground(gray)
        return self.update(suppress_overlapping(birds), self.index + 1, regions, gray=gray)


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
