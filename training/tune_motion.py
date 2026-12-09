import argparse
import os

import numpy as np

from training import video_eval as ve

VAR_THRESHOLDS = [16, 24, 32, 48, 64]
MIN_SHARES = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
MAX_RECALL_LOSS = 2.0

RULE = (f"Rule, fixed before looking at results: of all settings that lose at most {MAX_RECALL_LOSS:g} points of recall "
        "against the AI alone, pick the one with the fewest false alarms per frame. Ties go to the smaller min share.")


def main():
    parser = argparse.ArgumentParser(description="Tune the motion check on the held-back training videos (never the test videos)")
    parser.add_argument("images", nargs="?", default=os.path.join("datasets", "fbd_sv", "images", "val_motion"))
    parser.add_argument("--out", default=os.path.join("experiments", "results", "motion_tuning.txt"))
    args = parser.parse_args()
    if os.path.basename(os.path.normpath(args.images)) == "val":
        raise SystemExit("Refusing to tune on the test videos.")

    detections = ve.detect(args.images)
    base = ve.metrics(ve.score(detections)[0].sum(axis=0))
    lines = [f"Motion-check tuning on {args.images}: {len(detections)} videos, {int(sum(len(v) for v in detections.values()))} frames",
             RULE, "",
             f"AI alone: recall {base['recall all']:.1f}%, false alarms per frame {base['false per frame']:.3f}", "",
             f"{'var':>5} {'min share':>10} {'recall':>8} {'loss':>6} {'false/fr':>9} {'cut':>6}"]
    best = None
    for var in VAR_THRESHOLDS:
        shares = ve.motion_shares(args.images, detections, var)
        for share in MIN_SHARES:
            m = ve.metrics(ve.score(detections, shares, share)[0].sum(axis=0))
            loss = base["recall all"] - m["recall all"]
            cut = 100 * (1 - m["false per frame"] / base["false per frame"])
            lines.append(f"{var:5g} {share:10g} {m['recall all']:7.1f}% {loss:6.1f} {m['false per frame']:9.3f} {cut:5.0f}%")
            if loss <= MAX_RECALL_LOSS and (best is None or m["false per frame"] < best[2] - 1e-12):
                best = (var, share, m["false per frame"], loss, cut)
        print(lines[-1], flush=True)

    lines.append("")
    if best is None:
        lines.append("No setting met the rule; keep the motion check off.")
    else:
        var, share, _, loss, cut = best
        lines.append(f"Chosen: MOTION_VAR_THRESHOLD = {var:g}, MOTION_MIN_SHARE = {share:g} "
                     f"(recall loss {loss:.1f} points, false alarms cut {cut:.0f}% on the tuning videos)")
    text = "\n".join(lines)
    print("\n" + text)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
