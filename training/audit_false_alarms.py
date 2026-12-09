import argparse
import os
import random

import cv2
import numpy as np

from altamont import config
from altamont.detection import find_birds, load_model
from altamont.pipeline import resize_frame
from training.false_alarms import match, read_boxes

TILE = 160


def context_crop(frame, bbox, scale: float = 3.0, min_side: int = 64):
    x, y, w, h = bbox
    side = int(max(min_side, max(w, h) * scale))
    cx, cy = x + w // 2, y + h // 2
    height, width = frame.shape[:2]
    x1, y1 = max(0, cx - side // 2), max(0, cy - side // 2)
    x2, y2 = min(width, x1 + side), min(height, y1 + side)
    crop = frame[y1:y2, x1:x2].copy()
    cv2.rectangle(crop, (x - x1, y - y1), (x - x1 + w, y - y1 + h), (0, 0, 255), 1)
    return cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_NEAREST if side < TILE else cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description="Make contact sheets of false alarms so a person can check which are real mistakes")
    parser.add_argument("frames", help="text file with one frame path per line (from false_alarms.py --save-mistakes)")
    parser.add_argument("--out", default=os.path.join("experiments", "results", "false_alarm_audit"))
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--per-sheet", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    paths = [p.strip() for p in open(args.frames) if p.strip()]
    random.shuffle(paths)
    model, is_coco = load_model()

    tiles, notes = [], []
    for path in paths:
        if len(tiles) >= args.count:
            break
        frame = resize_frame(cv2.imread(path))
        label_path = os.path.splitext(path.replace("images", "labels"))[0] + ".txt"
        truth = read_boxes(label_path, config.FRAME_WIDTH, config.FRAME_HEIGHT)
        _, extra = match(truth, find_birds(model, is_coco, frame), 0.3)
        if not extra:
            continue
        bird = random.choice(extra)
        tile = context_crop(frame, bird["bbox"])
        cv2.putText(tile, str(len(tiles) + 1), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
        notes.append(f"{len(tiles)}\t{path}\t{bird['name']}\t{bird['conf']:.2f}\t{bird['bbox']}\ttruth_boxes={len(truth)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cols = 8
    for sheet, start in enumerate(range(0, len(tiles), args.per_sheet), 1):
        group = tiles[start:start + args.per_sheet]
        rows = (len(group) + cols - 1) // cols
        canvas = np.full((rows * TILE, cols * TILE, 3), 40, np.uint8)
        for i, tile in enumerate(group):
            r, c = divmod(i, cols)
            canvas[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = tile
        cv2.imwrite(f"{args.out}_{sheet}.jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved {args.out}_{sheet}.jpg")
    with open(args.out + ".tsv", "w") as f:
        f.write("tile\tframe\tlabel\tconf\tbbox\tnote\n" + "\n".join(notes) + "\n")
    print(f"Saved {args.out}.tsv ({len(tiles)} false alarms)")


if __name__ == "__main__":
    main()
