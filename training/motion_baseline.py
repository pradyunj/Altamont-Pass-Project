import argparse
import glob
import os
import time
from collections import Counter, defaultdict

import cv2

from altamont import config
from altamont.pipeline import resize_frame
from training.false_alarms import SIZE_BINS, match, read_boxes, size_bin


class MotionDetector:
    """The classic non-AI approach: learn what the background looks like and flag anything that moves."""

    def __init__(self, min_area: int = 4, max_area: int = 20000):
        self.subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=False)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.min_area, self.max_area = min_area, max_area

    def __call__(self, frame) -> list:
        mask = self.subtractor.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for contour in contours:
            if self.min_area <= cv2.contourArea(contour) <= self.max_area:
                found.append({"bbox": cv2.boundingRect(contour), "name": "Moving object", "conf": 1.0})
        return found


def video_of(path: str) -> str:
    return os.path.basename(path).rsplit("_", 1)[0]


def main():
    parser = argparse.ArgumentParser(description="Score a motion-detection (background subtraction) baseline the same way as the AI")
    parser.add_argument("images", help="folder of video frames named <video>_<frame>.jpg")
    parser.add_argument("--iou", type=float, default=0.3)
    args = parser.parse_args()

    label_dir = args.images.replace("images", "labels")
    videos = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.images, "*.jpg"))):
        videos[video_of(path)].append(path)

    found_by_size, total_by_size = Counter(), Counter()
    false_alarms, empty_frames, empty_with_alarm, frames = 0, 0, 0, 0
    seconds = 0.0
    for paths in videos.values():
        detect = MotionDetector()
        for path in paths:
            frame = resize_frame(cv2.imread(path))
            name = os.path.splitext(os.path.basename(path))[0]
            truth = read_boxes(os.path.join(label_dir, name + ".txt"), config.FRAME_WIDTH, config.FRAME_HEIGHT)
            start = time.perf_counter()
            found = detect(frame)
            seconds += time.perf_counter() - start
            frames += 1

            hits, extra = match(truth, found, args.iou)
            for box, hit in zip(truth, hits):
                label = size_bin(box)
                total_by_size[label] += 1
                found_by_size[label] += hit
            false_alarms += len(extra)
            if not truth:
                empty_frames += 1
                empty_with_alarm += bool(extra)

    print(f"{frames} frames from {len(videos)} videos\n\nBirds found, by size:")
    for _, _, label in SIZE_BINS:
        if total_by_size[label]:
            print(f"  {label:18s} {found_by_size[label]:5d} / {total_by_size[label]:5d}  ({100 * found_by_size[label] / total_by_size[label]:.1f}%)")
    total = sum(total_by_size.values())
    print(f"  {'all':18s} {sum(found_by_size.values()):5d} / {total:5d}  ({100 * sum(found_by_size.values()) / total:.1f}%)")
    print(f"\nFalse alarms: {false_alarms} ({false_alarms / frames:.2f} per frame)")
    if empty_frames:
        print(f"  bird-free frames with any false alarm: {empty_with_alarm} / {empty_frames} ({100 * empty_with_alarm / empty_frames:.1f}%)")
    print(f"Speed: {1000 * seconds / frames:.1f} ms per frame")
    print("Note: motion detection can't tell a bird from a moving leaf, blade or cloud, and can't name the species.")


if __name__ == "__main__":
    main()
