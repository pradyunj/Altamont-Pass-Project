import argparse
import glob
import os
import random
import shutil


def link(src: str, dst: str):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def relabel_as_bird(src_label: str, dst_label: str):
    lines = []
    if os.path.exists(src_label):
        with open(src_label) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 5:
                    lines.append("0 " + " ".join(parts[1:]))
    with open(dst_label, "w") as f:
        f.write("".join(line + "\n" for line in lines))
    return len(lines)


def add_images(image_paths, label_dir_of, out: str, split: str, prefix: str) -> tuple:
    image_out = os.path.join(out, "images", split)
    label_out = os.path.join(out, "labels", split)
    os.makedirs(image_out, exist_ok=True)
    os.makedirs(label_out, exist_ok=True)
    with_birds, empty = 0, 0
    for path in image_paths:
        stem, ext = os.path.splitext(os.path.basename(path))
        link(path, os.path.join(image_out, prefix + stem + ext))
        birds = relabel_as_bird(os.path.join(label_dir_of(path), stem + ".txt"), os.path.join(label_out, prefix + stem + ".txt"))
        if birds:
            with_birds += 1
        else:
            empty += 1
    return with_birds, empty


def video_of(path: str) -> str:
    return os.path.basename(path).rsplit("_", 1)[0]


def main():
    parser = argparse.ArgumentParser(description="Build a one-class 'bird' detector dataset from NABirds close-ups and FBD-SV video frames")
    parser.add_argument("--nabirds", default=os.path.join("datasets", "altamont_birds"))
    parser.add_argument("--fbdsv", default=os.path.join("datasets", "fbd_sv"))
    parser.add_argument("--out", default=os.path.join("datasets", "bird_detector"))
    parser.add_argument("--val-videos", type=float, default=0.1, help="share of FBD-SV training videos held back for validation")
    parser.add_argument("--max-empty", type=float, default=0.1, help="bird-free frames as a share of the training set")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    if os.path.exists(args.out):
        shutil.rmtree(args.out)

    nabirds_labels = lambda p: os.path.dirname(p).replace("images", "labels")
    fbd_labels = lambda p: os.path.dirname(p).replace("images", "labels")
    counts = {}

    for split in ("train", "val", "test"):
        paths = [p for p in sorted(glob.glob(os.path.join(args.nabirds, "images", split, "*"))) if "_copy" not in p]
        counts[(split, "NABirds")] = add_images(paths, nabirds_labels, args.out, split, "nab_")

    fbd_train = sorted(glob.glob(os.path.join(args.fbdsv, "images", "train", "*.jpg")))
    videos = sorted({video_of(p) for p in fbd_train})
    random.shuffle(videos)
    val_videos = set(videos[:int(len(videos) * args.val_videos)])

    train_frames = [p for p in fbd_train if video_of(p) not in val_videos]
    val_frames = [p for p in fbd_train if video_of(p) in val_videos]

    def has_birds(p):
        label = os.path.join(fbd_labels(p), os.path.splitext(os.path.basename(p))[0] + ".txt")
        return os.path.exists(label) and os.path.getsize(label) > 0

    birds = [p for p in train_frames if has_birds(p)]
    empty = [p for p in train_frames if not has_birds(p)]
    train_total = counts[("train", "NABirds")][0] + counts[("train", "NABirds")][1] + len(birds)
    keep_empty = int(train_total * args.max_empty / (1 - args.max_empty))
    random.shuffle(empty)
    counts[("train", "FBD-SV")] = add_images(birds + empty[:keep_empty], fbd_labels, args.out, "train", "fbd_")
    counts[("val", "FBD-SV")] = add_images(val_frames, fbd_labels, args.out, "val", "fbd_")
    test_frames = sorted(glob.glob(os.path.join(args.fbdsv, "images", "val", "*.jpg")))
    counts[("test", "FBD-SV")] = add_images(test_frames, fbd_labels, args.out, "test", "fbd_")

    for (split, source), (with_birds, empty_count) in sorted(counts.items()):
        print(f"{split:5s} {source:8s} {with_birds:6d} with birds, {empty_count:5d} bird-free")
    print(f"FBD-SV videos held back for val: {len(val_videos)} of {len(videos)}")

    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n  0: bird\n")
    print(f"Saved {yaml_path}")


if __name__ == "__main__":
    main()
