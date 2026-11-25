import argparse
import os

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train the YOLOv8n-P2 raptor detector")
    parser.add_argument("--data", default=os.path.join("datasets", "altamont_birds", "data.yaml"))
    parser.add_argument("--arch", default=os.path.join("models", "yolov8n-p2.yaml"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--name", default="yolov8n_p2_raptors")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    run_dir = os.path.join("runs", "detect", "runs", args.name)
    if args.resume:
        model = YOLO(os.path.join(run_dir, "weights", "last.pt"))
        model.train(resume=True)
        return

    model = YOLO(args.arch).load("yolov8n.pt")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        optimizer="AdamW",
        lr0=0.001,
        patience=15,
        scale=0.7,
        degrees=10,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
        project="runs",
        name=args.name,
        exist_ok=True,
        workers=4,
        plots=True,
    )


if __name__ == "__main__":
    main()
