import argparse
import glob
import os
import xml.etree.ElementTree as ET

import cv2


def read_voc(xml_path: str) -> list:
    if not os.path.exists(xml_path):
        return []
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.iter("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        x1, y1, x2, y2 = (float(box.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def to_yolo(box, width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"


def convert_split(root: str, label_root: str, out: str, split: str, stride: int) -> tuple:
    image_dir = os.path.join(out, "images", split)
    label_dir = os.path.join(out, "labels", split)
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    saved, with_birds, empty = 0, 0, []
    videos = sorted(glob.glob(os.path.join(root, "videos", split, "*.mp4")))
    for video_path in videos:
        name = os.path.splitext(os.path.basename(video_path))[0]
        cap = cv2.VideoCapture(video_path)
        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_num % stride == 0:
                stem = f"{name}_{frame_num:06d}"
                boxes = read_voc(os.path.join(label_root, split, stem + ".xml"))
                height, width = frame.shape[:2]
                image_path = os.path.join(image_dir, stem + ".jpg")
                cv2.imwrite(image_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                with open(os.path.join(label_dir, stem + ".txt"), "w") as f:
                    f.write("".join(to_yolo(b, width, height) + "\n" for b in boxes))
                saved += 1
                if boxes:
                    with_birds += 1
                else:
                    empty.append(os.path.abspath(image_path))
            frame_num += 1
        cap.release()
    print(f"{split:5s}: {len(videos)} videos, {saved} frames saved, {with_birds} with birds, {len(empty)} bird-free")
    return saved, empty


def main():
    parser = argparse.ArgumentParser(description="Turn FBD-SV-2024 videos into frames with one-class YOLO labels")
    parser.add_argument("fbdsv_dir", help="the unzipped FBD-SV-2024 folder (has videos/)")
    parser.add_argument("--labels", help="folder holding labels/train and labels/val (default: <fbdsv_dir>/labels_extract/labels)")
    parser.add_argument("--out", default=os.path.join("datasets", "fbd_sv"))
    parser.add_argument("--train-stride", type=int, default=3, help="keep every Nth training frame (neighbouring frames are near copies)")
    args = parser.parse_args()

    label_root = args.labels or os.path.join(args.fbdsv_dir, "labels_extract", "labels")
    convert_split(args.fbdsv_dir, label_root, args.out, "val", 1)
    _, empty = convert_split(args.fbdsv_dir, label_root, args.out, "train", args.train_stride)

    list_path = os.path.join(args.out, "bird_free_train.txt")
    with open(list_path, "w") as f:
        f.write("\n".join(empty) + "\n")
    print(f"Saved {len(empty)} bird-free training frames to {list_path}")


if __name__ == "__main__":
    main()
