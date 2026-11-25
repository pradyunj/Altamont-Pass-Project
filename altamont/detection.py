import cv2
from ultralytics import YOLO

from altamont import config


def load_model(model_path: str = config.MODEL_PATH):
    model = YOLO(model_path)
    is_coco = model.names.get(config.COCO_BIRD_CLASS) == "bird"
    return model, is_coco


def find_birds(model, is_coco: bool, frame) -> list:
    if is_coco:
        results = model.predict(source=frame, verbose=False, conf=config.CONFIDENCE_THRESHOLD, classes=[config.COCO_BIRD_CLASS])
    else:
        results = model.predict(source=frame, verbose=False, conf=min(config.CLASS_CONFIDENCE.values()))

    boxes = results[0].boxes
    if len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)

    birds = []
    for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, classes):
        if is_coco:
            name, protected = config.UNCLASSIFIED_BIRD
        elif cls in config.TAXONOMY and conf >= config.CLASS_CONFIDENCE.get(cls, config.CONFIDENCE_THRESHOLD):
            name, protected = config.TAXONOMY[cls]
        else:
            continue
        birds.append({"bbox": (x1, y1, x2 - x1, y2 - y1), "name": name, "protected": protected, "conf": float(conf)})
    return birds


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
    votes[name]["score"] += bird["conf"]
    votes[name]["checks"] += 1

    winner = max(votes, key=lambda n: votes[n]["score"])
    protected = votes[winner]["protected"]

    settled = sum(v["checks"] for v in votes.values()) >= config.LABEL_SETTLE_CHECKS
    if not settled:
        if winner in config.LOOKALIKES or any(v["protected"] for v in votes.values()):
            protected = True

    return {**bird, "name": winner, "protected": protected}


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


class BirdTracker:
    def __init__(self, model, is_coco: bool, every_n: int = 5, tracker_name: str = "MIL"):
        if create_tracker(tracker_name) is None:
            raise ValueError(f"{tracker_name} tracker isn't in this OpenCV build. Options: {', '.join(available_trackers())}")
        self.model = model
        self.is_coco = is_coco
        self.every_n = max(1, every_n)
        self.tracker_name = tracker_name
        self.tracker = None
        self.target = None
        self.votes = {}
        self.frames_since_yolo = 0

    def update(self, frame):
        if self.target is None or self.frames_since_yolo >= self.every_n - 1:
            self.run_yolo(frame)
        else:
            self.run_tracker(frame)
        return self.target

    def run_yolo(self, frame):
        self.frames_since_yolo = 0
        last_bbox = self.target["bbox"] if self.target else None
        chosen = pick_target(find_birds(self.model, self.is_coco, frame), last_bbox)

        if chosen is None:
            if self.target is not None:
                self.run_tracker(frame)
            return

        same_bird = last_bbox is not None and compute_iou(last_bbox, chosen["bbox"]) >= config.IOU_MATCH_THRESHOLD
        if not same_bird:
            self.votes = {}
        self.target = vote_label(self.votes, chosen)
        self.tracker = create_tracker(self.tracker_name)
        self.tracker.init(frame, chosen["bbox"])

    def run_tracker(self, frame):
        self.frames_since_yolo += 1
        ret, bbox = self.tracker.update(frame)
        if ret:
            self.target = {**self.target, "bbox": tuple(int(v) for v in bbox)}
        else:
            self.target = None
