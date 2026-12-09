import argparse
import gc
import os

import torch
from ultralytics import YOLO
from ultralytics.utils import tal


def patch_mps_assigner():
    """Run the label-matching step (TaskAlignedAssigner) on the CPU when training on an Apple-chip GPU (MPS).
    Its tensor shapes change with the number of birds in every batch, and MPS compiles and keeps a new program
    for each shape, so memory grows without limit (we saw 150 GB+). It also sometimes fails there with a
    'shape mismatch' error. The step is small, so the CPU barely slows training."""
    original = tal.TaskAlignedAssigner._forward

    def forward(self, *tensors):
        device = tensors[0].device
        if device.type != "mps":
            return original(self, *tensors)
        result = original(self, *(t.cpu() for t in tensors))
        return tuple(t.to(device) for t in result)

    tal.TaskAlignedAssigner._forward = forward


def release_mps_memory(every: int = 25):
    """PyTorch on Apple chips keeps freed GPU memory cached and never hands it back, so a long run slowly fills
    RAM and then swap. Hand the cache back every few batches."""
    count = {"n": 0}

    def on_batch_end(trainer):
        count["n"] += 1
        if count["n"] % every == 0:
            gc.collect()
            torch.mps.empty_cache()

    def on_epoch_end(trainer):
        gc.collect()
        torch.mps.empty_cache()

    return {"on_train_batch_end": on_batch_end, "on_fit_epoch_end": on_epoch_end}


def add_callbacks(model, device: str):
    if device == "mps":
        for event, fn in release_mps_memory().items():
            model.add_callback(event, fn)


def main():
    parser = argparse.ArgumentParser(description="Train the YOLOv8n-P2 raptor detector")
    parser.add_argument("--data", default=os.path.join("datasets", "altamont_birds", "data.yaml"))
    parser.add_argument("--arch", default=os.path.join("models", "yolov8n-p2.yaml"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--name", default="yolov8n_p2_raptors")
    parser.add_argument("--weights", default="yolov8n.pt", help="starting weights (layers that match are reused)")
    parser.add_argument("--scale", type=float, default=0.7, help="random zoom range; lower keeps tiny birds visible")
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--lr0", type=float, default=0.001, help="starting learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="final learning rate, as a share of lr0")
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.device == "mps":
        patch_mps_assigner()

    run_dir = os.path.join("runs", "detect", "runs", args.name)
    if args.resume:
        model = YOLO(os.path.join(run_dir, "weights", "last.pt"))
        add_callbacks(model, args.device)
        model.train(resume=True)
        return

    model = YOLO(args.arch).load(args.weights)
    add_callbacks(model, args.device)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        patience=15,
        scale=args.scale,
        degrees=10,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=args.close_mosaic,
        project="runs",
        name=args.name,
        exist_ok=True,
        workers=4,
        plots=True,
    )


if __name__ == "__main__":
    main()
