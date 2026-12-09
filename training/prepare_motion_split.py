import argparse
import glob
import os

import cv2

from training.prepare_fbdsv import read_voc, to_yolo


def video_of(path: str) -> str:
    return os.path.basename(path).rsplit("_", 1)[0]


def main():
    parser = argparse.ArgumentParser(
        description="Build the motion-check tuning set: every frame of the FBD-SV training videos the detector held back "
                    "for validation (it never trained on them). Keeps tuning off the 83 test videos.")
    parser.add_argument("fbdsv_dir", nargs="?", default=os.path.join("datasets", "raw", "fbd_sv", "FBD-SV-2024"))
    parser.add_argument("--held-back", default=os.path.join("datasets", "bird_detector", "images", "val"),
                        help="the detector's validation folder; its fbd_ frames name the held-back videos")
    parser.add_argument("--out", default=os.path.join("datasets", "fbd_sv"))
    args = parser.parse_args()

    names = sorted({video_of(p)[len("fbd_"):] for p in glob.glob(os.path.join(args.held_back, "fbd_*.jpg"))})
    test_names = {video_of(p) for p in glob.glob(os.path.join(args.out, "images", "val", "*.jpg"))}
    overlap = set(names) & test_names
    if overlap:
        raise SystemExit(f"Held-back videos overlap the test videos: {sorted(overlap)}")

    image_dir = os.path.join(args.out, "images", "val_motion")
    label_dir = os.path.join(args.out, "labels", "val_motion")
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)
    label_root = os.path.join(args.fbdsv_dir, "labels_extract", "labels", "train")

    frames, with_birds = 0, 0
    for name in names:
        cap = cv2.VideoCapture(os.path.join(args.fbdsv_dir, "videos", "train", name + ".mp4"))
        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            stem = f"{name}_{frame_num:06d}"
            boxes = read_voc(os.path.join(label_root, stem + ".xml"))
            height, width = frame.shape[:2]
            cv2.imwrite(os.path.join(image_dir, stem + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(label_dir, stem + ".txt"), "w") as f:
                f.write("".join(to_yolo(b, width, height) + "\n" for b in boxes))
            frames += 1
            with_birds += bool(boxes)
            frame_num += 1
        cap.release()
    print(f"val_motion: {len(names)} videos, {frames} frames, {with_birds} with birds, none shared with the {len(test_names)} test videos")


if __name__ == "__main__":
    main()
