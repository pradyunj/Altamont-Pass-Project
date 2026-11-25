import argparse
import os
import random
import shutil
from collections import Counter

CLASS_NAMES = ["Eagle", "Vulture", "Raven / Hawk", "Other bird"]

SPECIES_TO_CLASS = {
    "Golden Eagle": 0,
    "Bald Eagle": 0,
    "Turkey Vulture": 1,
    "Black Vulture": 1,
    "California Condor": 1,
    "Common Raven": 2,
    "Chihuahuan Raven": 2,
    "American Crow": 2,
    "Red-tailed Hawk": 2,
    "Ferruginous Hawk": 2,
    "Swainson's Hawk": 2,
    "Rough-legged Hawk": 2,
    "Red-shouldered Hawk": 2,
    "Northern Harrier": 2,
}


def read_table(path: str) -> dict:
    table = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                table[parts[0]] = parts[1]
    return table


def species_name(class_name: str) -> str:
    return class_name.split(" (")[0].strip()


def find_class(class_id: str, classes: dict, parents: dict):
    while class_id is not None:
        name = species_name(classes.get(class_id, ""))
        if name in SPECIES_TO_CLASS:
            return SPECIES_TO_CLASS[name]
        class_id = parents.get(class_id)
    return 3


def to_yolo_box(x, y, w, h, img_w, img_h) -> str:
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    return f"{cx:.6f} {cy:.6f} {w / img_w:.6f} {h / img_h:.6f}"


def main():
    parser = argparse.ArgumentParser(description="Turn NABirds into a 4-class YOLO dataset")
    parser.add_argument("nabirds_dir", help="the unzipped nabirds folder (has images/ and images.txt)")
    parser.add_argument("--out", default=os.path.join("datasets", "altamont_birds"))
    parser.add_argument("--other-ratio", type=int, default=2, help="how many 'other bird' images to keep per raptor image")
    parser.add_argument("--val-fraction", type=float, default=0.25, help="share of NABirds' test split used for val")
    parser.add_argument("--test-fraction", type=float, default=0.25, help="share of NABirds' test split kept as the final test set")
    parser.add_argument("--repeat", type=int, default=3, help="how many times eagle and vulture photos appear in train")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = args.nabirds_dir
    images = read_table(os.path.join(root, "images.txt"))
    labels = read_table(os.path.join(root, "image_class_labels.txt"))
    boxes = read_table(os.path.join(root, "bounding_boxes.txt"))
    sizes = read_table(os.path.join(root, "sizes.txt"))
    is_train = read_table(os.path.join(root, "train_test_split.txt"))
    classes = read_table(os.path.join(root, "classes.txt"))
    parents = read_table(os.path.join(root, "hierarchy.txt"))

    random.seed(args.seed)
    splits = {"train": [], "val": [], "test": []}
    for image_id in images:
        if image_id not in boxes or image_id not in sizes:
            continue
        cls = find_class(labels[image_id], classes, parents)
        if is_train.get(image_id) == "1":
            split = "train"
        else:
            roll = random.random()
            if roll < args.val_fraction:
                split = "val"
            elif roll < args.val_fraction + args.test_fraction:
                split = "test"
            else:
                split = "train"
        splits[split].append((image_id, cls))

    for split, items in splits.items():
        raptors = [item for item in items if item[1] != 3]
        others = [item for item in items if item[1] == 3]
        random.shuffle(others)
        splits[split] = raptors + others[:len(raptors) * args.other_ratio]
        if split == "train":
            rare = [item for item in raptors if item[1] in (0, 1)]
            splits[split] += [(image_id, cls, copy) for copy in range(1, args.repeat) for image_id, cls in rare]

    if os.path.exists(args.out):
        shutil.rmtree(args.out)

    for split, items in splits.items():
        image_dir = os.path.join(args.out, "images", split)
        label_dir = os.path.join(args.out, "labels", split)
        os.makedirs(image_dir)
        os.makedirs(label_dir)

        for item in items:
            image_id, cls = item[0], item[1]
            src = os.path.join(root, "images", images[image_id])
            name = image_id.replace("-", "")
            if len(item) == 3:
                name += f"_copy{item[2]}"
            ext = os.path.splitext(src)[1]
            dst = os.path.join(image_dir, name + ext)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy(src, dst)

            img_w, img_h = (float(v) for v in sizes[image_id].split())
            x, y, w, h = (float(v) for v in boxes[image_id].split())
            with open(os.path.join(label_dir, name + ".txt"), "w") as f:
                f.write(f"{cls} {to_yolo_box(x, y, w, h, img_w, img_h)}\n")

        counts = Counter(item[1] for item in items)
        print(f"{split:5s}: {len(items):5d} images | " + " | ".join(f"{CLASS_NAMES[c]}: {counts[c]}" for c in range(4)))

    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(args.out)}\n")
        f.write("train: images/train\nval: images/val\ntest: images/test\n\nnames:\n")
        for i, name in enumerate(CLASS_NAMES):
            f.write(f"  {i}: {name}\n")
    print(f"Saved {yaml_path}")


if __name__ == "__main__":
    main()
