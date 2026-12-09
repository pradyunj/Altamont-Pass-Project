import argparse
import glob
import os
from collections import Counter, defaultdict

import cv2
import numpy as np

from altamont import config
from altamont.detection import find_birds, load_model
from altamont.motion import MotionGate
from altamont.pipeline import resize_frame
from training.false_alarms import SIZE_BINS, match, read_boxes, size_bin


def video_of(path: str) -> str:
    return os.path.basename(path).rsplit("_", 1)[0]


def main():
    parser = argparse.ArgumentParser(description="Score the AI detector with and without the motion check, on video frames")
    parser.add_argument("images", help="folder of video frames named <video>_<frame>.jpg")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[960])
    parser.add_argument("--iou", type=float, default=0.3)
    args = parser.parse_args()

    label_dir = args.images.replace("images", "labels")
    videos = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.images, "*.jpg"))):
        videos[video_of(path)].append(path)
    model, is_coco = load_model()

    for imgsz in args.imgsz:
        config.DETECTOR_SIZE = config.INFERENCE_SIZE = imgsz
        stats = {mode: {"found": Counter(), "total": Counter(), "false": Counter(), "empty_alarm": 0} for mode in ("AI only", "AI + moving")}
        empty_frames, frames = 0, 0
        for paths in videos.values():
            gate = MotionGate()
            for path in paths:
                frame = resize_frame(cv2.imread(path))
                name = os.path.splitext(os.path.basename(path))[0]
                truth = read_boxes(os.path.join(label_dir, name + ".txt"), config.FRAME_WIDTH, config.FRAME_HEIGHT)
                birds = find_birds(model, is_coco, frame)
                moving = gate.filter(frame, birds)
                frames += 1
                empty_frames += not truth
                for mode, found in (("AI only", birds), ("AI + moving", moving)):
                    s = stats[mode]
                    hits, extra = match(truth, found, args.iou)
                    for box, hit in zip(truth, hits):
                        s["total"][size_bin(box)] += 1
                        s["found"][size_bin(box)] += hit
                    for bird in extra:
                        s["false"][bird["name"]] += 1
                    if not truth and extra:
                        s["empty_alarm"] += 1

        print(f"\n=== detector size {imgsz}, {frames} frames from {len(videos)} videos ===")
        header = f"{'':20s}" + "".join(f"{mode:>16s}" for mode in stats)
        print(header)
        for _, _, label in SIZE_BINS + [(0, 0, "all")]:
            row = f"{label:20s}"
            for s in stats.values():
                found = sum(s["found"].values()) if label == "all" else s["found"][label]
                total = sum(s["total"].values()) if label == "all" else s["total"][label]
                row += f"{100 * found / max(total, 1):15.1f}%"
            print(row)
        print(f"{'false alarms':20s}" + "".join(f"{sum(s['false'].values()):16d}" for s in stats.values()))
        print(f"{'false eagle /1000fr':20s}" + "".join(f"{1000 * s['false']['Eagle'] / frames:16.1f}" for s in stats.values()))
        print(f"{'bird-free w/ alarm':20s}" + "".join(f"{100 * s['empty_alarm'] / max(empty_frames, 1):15.1f}%" for s in stats.values()))


if __name__ == "__main__":
    main()
