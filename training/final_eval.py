import argparse
import os

from altamont import config
from training import video_eval as ve

SHOW = ["recall tiny", "recall small", "recall medium", "recall large", "recall all",
        "false per frame", "false eagle /1000fr", "bird-free w/ alarm %"]


def main():
    parser = argparse.ArgumentParser(
        description="Score the locked system on the test videos, once, with 95% error bars and a step-by-step ablation")
    parser.add_argument("images", nargs="?", default=os.path.join("datasets", "fbd_sv", "images", "val"))
    parser.add_argument("--ignore-regions", default=os.path.join("experiments", "ignore_regions.json"))
    parser.add_argument("--out", default=os.path.join("experiments", "results", "final_eval.txt"))
    args = parser.parse_args()

    detections = ve.detect(args.images)
    shares = ve.motion_shares(args.images, detections, config.MOTION_VAR_THRESHOLD)
    regions = ve.load_ignore_regions(args.ignore_regions)
    systems = {
        "AI only": ve.score(detections)[0],
        "+ clock mask": ve.score(detections, regions=regions)[0],
        "+ motion check": ve.score(detections, shares, config.MOTION_MIN_SHARE)[0],
        "+ both (final)": ve.score(detections, shares, config.MOTION_MIN_SHARE, regions)[0],
    }
    frames = int(systems["AI only"][:, ve.STAT_KEYS.index("frames")].sum())
    lines = [f"Test set {args.images}: {len(detections)} videos, {frames} frames. Scored once with settings locked beforehand:",
             f"  motion check var {config.MOTION_VAR_THRESHOLD:g}, min share {config.MOTION_MIN_SHARE:g} (from training/tune_motion.py on held-back training videos)",
             f"  clock mask from {args.ignore_regions} ({', '.join(regions) or 'none'})",
             f"95% intervals in brackets: {ve.RESAMPLES} resamples of whole videos.", ""]
    for name, table in systems.items():
        lines.append(name)
        stats = ve.bootstrap(table)
        for key in SHOW:
            digits = 3 if key == "false per frame" else 1
            lines.append(f"  {key:22s} {ve.fmt(*stats[key], digits=digits)}")
        lines.append(f"  {'false alarms (total)':22s} {int(stats['false alarms'][0])}")
        lines.append("")

    lines.append("Change against AI only, same videos resampled for both (95% interval):")
    for name in list(systems)[1:]:
        for key in ("recall all", "false per frame", "bird-free w/ alarm %"):
            digits = 3 if key == "false per frame" else 1
            lines.append(f"  {name:16s} {key:22s} {ve.fmt(*ve.paired_difference(systems['AI only'], systems[name], key), digits=digits)}")
    text = "\n".join(lines)
    print(text)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
