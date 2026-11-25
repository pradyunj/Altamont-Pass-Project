import argparse
import os

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Score a trained model on the held-out test images")
    parser.add_argument("--weights", default=os.path.join("runs", "detect", "runs", "yolov8n_p2_raptors", "weights", "best.pt"))
    parser.add_argument("--data", default=os.path.join("datasets", "altamont_birds", "data.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device,
                        project=os.path.abspath(os.path.join("experiments", "results")), name="test_eval", exist_ok=True, plots=True)

    print(f"\nTest set: mAP50 {metrics.box.map50:.3f} | mAP50-95 {metrics.box.map:.3f}")
    for i, name in model.names.items():
        p, r, ap50, ap = metrics.box.class_result(i)
        print(f"  {name:12s} precision {p:.3f} | recall {r:.3f} | AP50 {ap50:.3f}")
    print(f"Confusion matrix and PR curves saved in {os.path.join('experiments', 'results', 'test_eval')}")


if __name__ == "__main__":
    main()
