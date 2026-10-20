"""Close-up of a stretch of a recorded run: road band, road edges, racing line and the cars' tracks.

  python3 analysis/plot_stretch.py runs/<name> --s0 840 --s1 960 [--cars car1,car2] [--out stretch.png]

Useful to see why a car is slow or leaves the line in a given corner: the band is the room left
for the car axis (road edge minus the margin), coloured dots are the car's positions by speed.
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--s0", type=float, required=True, help="start of the stretch (m along the route)")
    ap.add_argument("--s1", type=float, required=True, help="end of the stretch (m)")
    ap.add_argument("--cars", default="car1", help="comma separated")
    ap.add_argument("--margin", type=float, default=1.5, help="planner margin, to draw the road edge")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = np.load(os.path.join(args.run, "path.npz"))
    c = pd.read_csv(os.path.join(args.run, "cars.csv"))
    xy, yaw, s = p["xy"], p["yaw"], p["s"]
    u = np.stack([-np.sin(yaw), np.cos(yaw)], 1)
    m = (s > args.s0) & (s < args.s1)
    fig, (ax, ak) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax.plot(*(xy + p["rel_lo"][:, None] * u)[m].T, "g-", lw=1, label="band (car axis)")
    ax.plot(*(xy + p["rel_hi"][:, None] * u)[m].T, "g-", lw=1)
    ax.plot(*(xy + (p["rel_lo"] - args.margin)[:, None] * u)[m].T, "k:", lw=0.8, label="road edge")
    ax.plot(*(xy + (p["rel_hi"] + args.margin)[:, None] * u)[m].T, "k:", lw=0.8)
    ax.plot(*xy[m].T, "r--", lw=1, label="racing line")
    sc = None
    for car in args.cars.split(","):
        cc = c[(c.car == car) & (c.s > args.s0) & (c.s < args.s1)]
        sc = ax.scatter(cc.x, cc.y, c=cc.v * 3.6, s=5, cmap="viridis")
        ak.plot(cc.s, cc.v * 3.6, label=f"{car} v")
        ak.plot(cc.s, cc.v_ref * 3.6, ls="--", lw=0.8, label=f"{car} profile")
    if sc is not None:
        plt.colorbar(sc, ax=ax, fraction=0.04, label="km/h")
    step = max(10, int((args.s1 - args.s0) / 12) // 10 * 10)
    for sm in np.arange(np.ceil(args.s0 / step) * step, args.s1, step):
        i = int(np.searchsorted(s, sm))
        ax.annotate(f"{sm:.0f}", xy[i], fontsize=7)
    ax.set_aspect("equal")
    ax.legend(fontsize=7)
    ax.set_title(f"{os.path.basename(os.path.normpath(args.run))}: s {args.s0:.0f}-{args.s1:.0f} m")
    k2 = ak.twinx()
    k2.plot(s[m], p["kappa"][m], color="0.5", lw=0.8, label="curvature")
    k2.set_ylabel("curvature (1/m)")
    ak.set_xlabel("s (m)")
    ak.set_ylabel("km/h")
    ak.legend(fontsize=7, loc="upper left")
    out = args.out or os.path.join(args.run, f"stretch_{args.s0:.0f}_{args.s1:.0f}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    print(out)


if __name__ == "__main__":
    main()
