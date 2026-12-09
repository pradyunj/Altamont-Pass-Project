import argparse
import glob
import os
import random
import shutil

import cv2

CLASS_FOLDERS = ["eagle", "vulture", "raven_hawk", "other_bird"]
LOW_RES_SIDES = [24, 32, 48, 64]


def read_box(label_path: str, width: int, height: int):
    with open(label_path) as f:
        parts = f.readline().split()
    if len(parts) != 5:
        return None
    cls = int(parts[0])
    cx, cy, w, h = (float(v) for v in parts[1:])
    return cls, (cx * width, cy * height, w * width, h * height)


def square_crop(image, box, pad: float = 0.15):
    cx, cy, w, h = box
    side = max(w, h) * (1 + pad)
    height, width = image.shape[:2]
    x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x2, y2 = int(min(width, cx + side / 2)), int(min(height, cy + side / 2))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image[y1:y2, x1:x2]


def low_res(crop, side: int, out_size: int):
    small = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def main():
    parser = argparse.ArgumentParser(description="Cut bird crops out of the NABirds dataset for the species classifier")
    parser.add_argument("--nabirds", default=os.path.join("datasets", "altamont_birds"))
    parser.add_argument("--out", default=os.path.join("datasets", "species_crops"))
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    if os.path.exists(args.out):
        shutil.rmtree(args.out)

    for split in ("train", "val", "test"):
        counts = [0] * len(CLASS_FOLDERS)
        for folder in CLASS_FOLDERS:
            os.makedirs(os.path.join(args.out, split, folder))

        for image_path in sorted(glob.glob(os.path.join(args.nabirds, "images", split, "*"))):
            stem = os.path.splitext(os.path.basename(image_path))[0]
            label_path = os.path.join(args.nabirds, "labels", split, stem + ".txt")
            if not os.path.exists(label_path):
                continue
            image = cv2.imread(image_path)
            if image is None:
                continue
            found = read_box(label_path, image.shape[1], image.shape[0])
            if found is None:
                continue
            cls, box = found
            crop = square_crop(image, box)
            if crop is None:
                continue

            folder = os.path.join(args.out, split, CLASS_FOLDERS[cls])
            crop = cv2.resize(crop, (args.size, args.size), interpolation=cv2.INTER_AREA)
            if split == "train" and "_copy" in stem:
                crop = low_res(crop, random.choice(LOW_RES_SIDES), args.size)
            cv2.imwrite(os.path.join(folder, stem + ".jpg"), crop)
            counts[cls] += 1

            if split == "train" and "_copy" not in stem:
                side = random.choice(LOW_RES_SIDES)
                cv2.imwrite(os.path.join(folder, f"{stem}_far{side}.jpg"), low_res(crop, side, args.size))
                counts[cls] += 1

        print(f"{split:5s}: " + " | ".join(f"{name} {n}" for name, n in zip(CLASS_FOLDERS, counts)))


if __name__ == "__main__":
    main()
