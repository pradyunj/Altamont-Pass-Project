import argparse
import glob
import os
from collections import Counter

import cv2
import numpy as np

from altamont import config
from altamont.detection import compute_iou, find_birds, load_model
from altamont.pipeline import resize_frame

SIZE_BINS = [(0, 16, "tiny  (<16 px)"), (16, 32, "small (16-32 px)"), (32, 64, "medium (32-64 px)"), (64, 1e9, "large (64+ px)")]
IMAGE_TYPES = ("*.jpg", "*.jpeg", "*.png")


def read_boxes(label_path: str, width: int, height: int) -> list:
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            cx, cy, w, h = (float(v) for v in parts[1:])
            boxes.append((int((cx - w / 2) * width), int((cy - h / 2) * height), int(w * width), int(h * height)))
    return boxes


def match(truth: list, found: list, iou_needed: float):
    used = set()
    hits = []
    for box in truth:
        best, best_iou = None, iou_needed
        for i, bird in enumerate(found):
            if i in used:
                continue
            iou = compute_iou(box, bird["bbox"])
            if iou >= best_iou:
                best, best_iou = i, iou
        hits.append(best is not None)
        if best is not None:
            used.add(best)
    extra = [bird for i, bird in enumerate(found) if i not in used]
    return hits, extra


def size_bin(box) -> str:
    side = (box[2] * box[3]) ** 0.5
    for low, high, name in SIZE_BINS:
        if low <= side < high:
            return name
    return SIZE_BINS[-1][2]


def main():
    parser = argparse.ArgumentParser(description="Count false alarms and missed birds by size on a folder of YOLO-labelled frames")
    parser.add_argument("images", help="folder of frames")
    parser.add_argument("--labels", help="folder of YOLO label files (default: images path with 'images' replaced by 'labels')")
    parser.add_argument("--model", help="a single YOLO model (default: the two-stage models if trained)")
    parser.add_argument("--imgsz", type=int, help="detector input size (bigger finds smaller birds, slower)")
    parser.add_argument("--iou", type=float, default=0.3, help="overlap needed to count a detection as the same bird")
    parser.add_argument("--save-mistakes", help="write the paths of frames with false alarms to this text file")
    args = parser.parse_args()

    label_dir = args.labels or args.images.replace("images", "labels")
    paths = sorted(p for pattern in IMAGE_TYPES for p in glob.glob(os.path.join(args.images, pattern)))
    if not paths:
        print(f"No images in {args.images}")
        return

    if args.imgsz:
        config.INFERENCE_SIZE = config.DETECTOR_SIZE = args.imgsz
    model, is_coco = load_model(args.model)
    found_by_size, total_by_size = Counter(), Counter()
    false_by_class = Counter()
    empty_frames, empty_with_alarm, bird_frames = 0, 0, 0
    mistakes = []

    for n, path in enumerate(paths, 1):
        frame = cv2.imread(path)
        if frame is None:
            continue
        height, width = frame.shape[:2]
        name = os.path.splitext(os.path.basename(path))[0]
        truth = read_boxes(os.path.join(label_dir, name + ".txt"), config.FRAME_WIDTH, config.FRAME_HEIGHT)
        found = find_birds(model, is_coco, resize_frame(frame))

        hits, extra = match(truth, found, args.iou)
        for box, hit in zip(truth, hits):
            label = size_bin((0, 0, box[2] * width / config.FRAME_WIDTH, box[3] * height / config.FRAME_HEIGHT))
            total_by_size[label] += 1
            found_by_size[label] += hit
        for bird in extra:
            false_by_class[bird["name"]] += 1

        if truth:
            bird_frames += 1
        else:
            empty_frames += 1
            empty_with_alarm += bool(extra)
        if extra:
            mistakes.append(path)
        if n % 500 == 0:
            print(f"  {n}/{len(paths)} frames")

    print(f"\n{len(paths)} frames: {bird_frames} with birds, {empty_frames} without")
    print("\nBirds found, by size in the original video:")
    for _, _, label in SIZE_BINS:
        if total_by_size[label]:
            print(f"  {label:18s} {found_by_size[label]:5d} / {total_by_size[label]:5d}  ({100 * found_by_size[label] / total_by_size[label]:.1f}%)")
    total = sum(total_by_size.values())
    if total:
        print(f"  {'all':18s} {sum(found_by_size.values()):5d} / {total:5d}  ({100 * sum(found_by_size.values()) / total:.1f}%)")

    print("\nFalse alarms (detections that match no real bird):")
    print(f"  total {sum(false_by_class.values())}, by label: {dict(false_by_class)}")
    if empty_frames:
        print(f"  bird-free frames with any false alarm: {empty_with_alarm} / {empty_frames} ({100 * empty_with_alarm / empty_frames:.1f}%)")
    print(f"  false eagle calls per 1,000 frames: {1000 * false_by_class['Eagle'] / len(paths):.1f}")

    if args.save_mistakes:
        with open(args.save_mistakes, "w") as f:
            f.write("\n".join(mistakes) + "\n")
        print(f"\nSaved {len(mistakes)} frames with false alarms to {args.save_mistakes}")


if __name__ == "__main__":
    main()
