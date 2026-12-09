import argparse
import os

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train the species classifier that runs on each detected bird")
    parser.add_argument("--data", default=os.path.join("datasets", "species_crops"))
    parser.add_argument("--weights", default=os.path.join("models", "raptors.pt"), help="backbone to start from")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--name", default="species_classifier")
    args = parser.parse_args()

    model = YOLO("yolov8n-cls.yaml").load(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        optimizer="AdamW",
        lr0=0.001,
        patience=10,
        fliplr=0.5,
        project=os.path.abspath("runs"),
        name=args.name,
        exist_ok=True,
        workers=4,
    )

    metrics = model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device)
    print(f"\nTest set: top-1 accuracy {metrics.top1:.3f}")


if __name__ == "__main__":
    main()
