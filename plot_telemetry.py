import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from altamont import config


def main():
    p = argparse.ArgumentParser(description="Plot a telemetry CSV written by main.py")
    p.add_argument("csv")
    p.add_argument("--out")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    if df.empty:
        print(f"No rows in {args.csv}")
        return

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    ax1.plot(df["time_s"], df["pitch_deg"], color="tab:red")
    ax1.set_ylabel("Pitch (deg)", color="tab:red")
    rpm_ax = ax1.twinx()
    rpm_ax.plot(df["time_s"], df["rpm"], color="tab:blue", linestyle="--")
    rpm_ax.set_ylabel("Rotor (rpm)", color="tab:blue")
    ax1.set_title(os.path.basename(args.csv))

    ax2.plot(df["time_s"], df["tortuosity"], color="tab:green")
    ax2.axhline(config.TORTUOSITY_THRESHOLD, color="gray", linestyle=":")
    ax2.set_ylabel("Tortuosity")
    ax2.set_ylim(0, 1.05)

    ttc = pd.to_numeric(df["ttc_s"], errors="coerce").where(lambda s: s < 1e6)
    ax3.plot(df["time_s"], ttc, color="tab:purple")
    ax3.axhline(config.TTC_CRITICAL_S, color="gray", linestyle=":")
    ax3.fill_between(df["time_s"], 0, df["curtailing"] * config.TTC_WARNING_S, color="tab:red", alpha=0.12, step="mid")
    ax3.set_ylabel("Time to rotor (s)")
    ax3.set_ylim(0, config.TTC_WARNING_S)
    ax3.set_xlabel("Time (s)")

    fig.tight_layout()
    out = args.out or os.path.splitext(args.csv)[0] + ".png"
    fig.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
