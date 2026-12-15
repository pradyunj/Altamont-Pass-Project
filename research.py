"""Score one reviewed crossing or a reviewed quiet stretch per telemetry CSV."""
import argparse
import csv
import json
import math
from pathlib import Path

from config import TTC_CRITICAL_S


def score(rows, entry=None, track=None):
    """Use video time, not wall time. Track must be verified for this run."""
    if entry is None and track is not None:
        raise ValueError("A quiet clip cannot have an entry track")
    if entry is not None and (not math.isfinite(entry) or entry <= 0):
        raise ValueError("Entry must be a positive video timestamp")
    if track is not None and track < 1:
        raise ValueError("Track IDs start at 1")

    last = None
    active = False
    starts = 0
    first = None
    other = False
    for number, row in enumerate(rows, 1):
        t = float(row["time_s"])
        if int(row["frame"]) != number or not math.isfinite(t):
            raise ValueError("Expected consecutive frames and finite timestamps")
        if (last is None and t != 0) or (last is not None and t <= last):
            raise ValueError("Video time must start at zero and increase")
        last = t
        if row["curtailing"] not in ("0", "1"):
            raise ValueError("Expected binary curtailing state")
        on = row["curtailing"] == "1"
        starts += int(on and not active)
        active = on
        ids = {int(i) for i in row["threat_ids"].split(";") if i}
        if ids and not on:
            raise ValueError("Threats must trigger the simulated slowdown")
        if entry is not None and entry - TTC_CRITICAL_S <= t < entry:
            if first is None and track in ids:
                first = t
            other |= bool(ids - {track})

    if not last or (entry is not None and entry > last):
        raise ValueError("Need a complete clip covering the reviewed interval")
    if entry is None:
        return dict(quiet_seconds=last, false_starts=starts, starts_per_hour=3600*starts/last)
    return dict(missed=first is None, lead_seconds=0 if first is None else entry-first,
                other_track_warned=other, available_history_seconds=min(entry, TTC_CRITICAL_S))


def synthetic():
    """Replay one noisy bird at 10 Hz. Only the offline warning switch changes."""
    import io
    from unittest.mock import patch

    import numpy as np

    from backend import CSV_COLUMNS, CurtailSwitch, Monitor
    from config import ROTOR_RADIUS_PX, TURBINE_CENTER

    rng = np.random.default_rng(824)
    cx, cy = TURBINE_CENTER
    for gap in (-ROTOR_RADIUS_PX, 5, 70):
        results = {n: [] for n in (1, 3, 5, 10)}
        for _ in range(30):
            monitor = Monitor(None, False, 1, "MIL")
            monitor.birds.motion = None
            switches = {n: CurtailSwitch() for n in results}
            logs = {n: io.StringIO() for n in results}
            writers = {n: csv.writer(stream) for n, stream in logs.items()}
            for writer in writers.values():
                writer.writerow(CSV_COLUMNS)
            streak = 0
            with patch("model.find_birds") as detect:
                for i in range(101):
                    dx, dy = np.rint(rng.normal(0, 3, 2)).astype(int)
                    x = cx - ROTOR_RADIUS_PX - 300 + 5*i + int(dx)
                    y = cy + ROTOR_RADIUS_PX + gap + int(dy)
                    detect.return_value = [dict(bbox=(x-5, y-5, 10, 10), conf=.9,
                                                protected=True, name="Bird")]
                    monitor.step(None, .1)
                    streak = streak + 1 if monitor.threat_ids else 0
                    row = dict(zip(CSV_COLUMNS, monitor.csv_row(i+1, i/10, 0)))
                    for n, switch in switches.items():
                        state = switch.update(streak >= n, .1)
                        sample = dict(row, curtailing=int(state),
                                      threat_ids=row["threat_ids"] if streak >= n else "")
                        writers[n].writerow(sample.values())
            for n, stream in logs.items():
                stream.seek(0)
                rows = csv.DictReader(stream)
                results[n].append(score(rows, 6, 1) if gap < 0 else score(rows))

        for n, runs in results.items():
            if gap < 0:
                print(n, "frames: misses", sum(r["missed"] for r in runs),
                      "mean lead (s)", round(sum(r["lead_seconds"] for r in runs)/30, 3))
            else:
                counts = [r["false_starts"] for r in runs]
                print(n, "frames: gap (px)", gap, "starts", sum(counts),
                      "clips with false warnings", sum(v > 0 for v in counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="compare warning delays on simulated flights")
    mode.add_argument("--quiet", action="store_true", help="reviewed clip with no projected entry")
    mode.add_argument("--entry", type=float, help="first projected crossing, in seconds")
    parser.add_argument("--track", type=int, help="verified bird ID in this run; omit for a missed bird")
    args = parser.parse_args()
    if args.synthetic:
        if args.log or args.track is not None:
            parser.error("Synthetic checks take no file or track")
        synthetic()
        raise SystemExit
    if not args.log:
        parser.error("Provide a telemetry CSV")
    with args.log.open(newline="") as stream:
        print(json.dumps(score(csv.DictReader(stream), args.entry, args.track), indent=2))
