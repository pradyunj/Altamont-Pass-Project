import argparse
import os

import numpy as np
from ultralytics import YOLO

from altamont import config


def best_cutoff(conf_values, precision, recall, beta: float, floor: float):
    b2 = beta ** 2
    score = (1 + b2) * precision * recall / (b2 * precision + recall + 1e-9)
    score = np.where(conf_values >= floor, score, -1)
    near_best = np.nonzero(score >= score.max() - 0.01)[0]
    i = near_best[-1]
    return float(conf_values[i]), float(precision[i]), float(recall[i])


def main():
    parser = argparse.ArgumentParser(description="Pick a confidence cutoff for each class using the val images")
    parser.add_argument("--weights", default=config.MODEL_PATH)
    parser.add_argument("--data", default=os.path.join("datasets", "altamont_birds", "data.yaml"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--protected-beta", type=float, default=2.0, help="F-beta for protected classes (2 = missing a bird counts double)")
    parser.add_argument("--floor", type=float, default=0.25, help="lowest cutoff allowed (val has no empty sky frames, so very low cutoffs aren't tested)")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split="val", conf=0.001, device=args.device, plots=False, verbose=False,
                        project=os.path.abspath(os.path.join("runs", "tune")), name="val", exist_ok=True)

    conf_values, precision_curve = metrics.box.curves_results[2][:2]
    recall_curve = metrics.box.curves_results[3][1]

    cutoffs = {}
    for row, cls in enumerate(metrics.box.ap_class_index):
        name, protected = config.TAXONOMY[int(cls)]
        beta = args.protected_beta if protected else 1.0
        cutoff, p, r = best_cutoff(conf_values, precision_curve[row], recall_curve[row], beta, args.floor)
        cutoffs[int(cls)] = round(cutoff, 2)
        print(f"{name:12s} cutoff {cutoff:.2f} | precision {p:.3f} | recall {r:.3f} | F{beta:g}")

    print(f"\nPut this in altamont/config.py:\nCLASS_CONFIDENCE = {cutoffs}")


if __name__ == "__main__":
    main()
