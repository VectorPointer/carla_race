"""Offline analysis of a recorded run (runs/<name>/): where the car loses time and what goes wrong.

  python3 analysis/analyze_run.py runs/<name> [--car car1] [--out report.png]

Prints a summary (time against the speed profile, braking without anything to brake for, stretches
off the line or outside the band, sliding, collisions) and saves a figure with the map of the run
and the signals along the route.
"""
import argparse
import json
import os

import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    raise SystemExit("needs pandas")


def lateral(path, x, y, idx):
    """Signed lateral position of (x, y) w.r.t. the racing line at idx (positive = right)."""
    yaw = path["yaw"][idx]
    return -np.sin(yaw) * (x - path["xy"][idx, 0]) + np.cos(yaw) * (y - path["xy"][idx, 1])


def segments(mask, s, min_len=1):
    """Contiguous True stretches of `mask` as (s_start, s_end, i0, i1)."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append((s[i], s[j], i, j))
            i = j + 1
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--car", default="car1")
    ap.add_argument("--out", default=None, help="figure file (default: <run>/report_<car>.png)")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.run, "meta.json")))
    path = dict(np.load(os.path.join(args.run, "path.npz")))
    c = pd.read_csv(os.path.join(args.run, "cars.csv"))
    c = c[(c.car == args.car) & (c["mode"] == "race")].reset_index(drop=True)
    ev = [json.loads(line) for line in open(os.path.join(args.run, "events.jsonl"))]
    dt = meta["dt"]
    s, v, v_t, v_ref = c.s.values, c.v.values, c.v_t.values, c.v_ref.values
    idx = np.clip(np.searchsorted(path["s"], s), 0, len(path["s"]) - 1)
    e = lateral(path, c.x.values, c.y.values, idx)

    # time against the car's own speed profile (if it rode exactly on it); the standing start and
    # the stop after the finish line are not driving faults, so they are left out of the fault lists
    ds = np.diff(s, prepend=s[0])
    # the profile brakes to a stop at the finish line: not a fault either
    prof = path.get(f"v_ref_{args.car}", path.get("v_ref"))
    s_end = meta["route_length"] - 80.0
    if prof is not None:
        i_end = len(prof) - 1
        while i_end > 0 and prof[i_end - 1] >= prof[i_end]:
            i_end -= 1
        s_end = path["s"][i_end]
    fair = (s > 100.0) & (s < s_end)
    t_prof = np.sum(ds / np.maximum(v_ref, 1.0))
    t_real = len(c) * dt
    res = meta["results"].get(args.car, {})
    print(f"== {args.run}  {args.car} ({meta['racers'].get(args.car, {}).get('type', '?')}), driver "
          f"{meta['args'].get('driver', '?')}")
    print(f"route {meta['route_length']:.0f} m, result: "
          f"{'%.1f s' % res['finish'] if res.get('finish') else 'DNF at %.0f m' % s[-1]}, "
          f"time spent on the recorded stretch {t_real:.1f} s vs {t_prof:.1f} s riding exactly on the "
          f"profile (+{t_real - t_prof:.1f} s)")

    # where the time goes: per 100 m, real time vs profile time
    print("\ntime lost against the profile, per 100 m (worst first):")
    edges = np.arange(0, s[-1] + 100, 100)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (s >= a) & (s < b) & fair
        if m.sum() < 2:
            continue
        lost = m.sum() * dt - np.sum(ds[m] / np.maximum(v_ref[m], 1.0))
        rows.append((lost, a, b, m))
    for lost, a, b, m in sorted(rows, key=lambda r: -r[0])[:6]:
        why = []
        if (c.n_threats[m] > 0).any():
            why.append("obstacle in the way")
        if (c.brake[m] > 0.2).any() and not (c.n_tracks[m] > 0).any():
            why.append("braking with nothing perceived")
        if (np.abs(c.beta[m]) > 0.1).any():
            why.append(f"sliding (max {np.degrees(np.abs(c.beta[m]).max()):.0f} deg)")
        if (c.out[m] > 0.3).any():
            why.append(f"outside the band (max {c.out[m].max():.1f} m)")
        if (v[m] < v_t[m] - 3).mean() > 0.3:
            why.append("below target (slow to accelerate)")
        print(f"  {a:5.0f}-{b:5.0f} m: +{lost:4.1f} s   v {v[m].min() * 3.6:3.0f}-{v[m].max() * 3.6:3.0f} km/h"
              f" (profile {v_ref[m].min() * 3.6:3.0f}-{v_ref[m].max() * 3.6:3.0f})   {', '.join(why)}")

    print("\nevents:")
    for x in ev:
        if x.get("car") == args.car and x["kind"] in ("collision", "mode", "dnf", "finish"):
            print("  ", {k: x[k] for k in x if k not in ("seg", "car")})
    brk_free = segments(((c.brake > 0.2) & (c.n_tracks == 0)).values & fair, s, 5)
    print(f"\nbraking with nothing perceived (start and finish excluded): {len(brk_free)} stretches")
    for a, b, i0, i1 in brk_free:
        ahead = path["s"].searchsorted(a)
        dip = v_ref[i0:].min() if i0 < len(v_ref) else np.nan
        k = np.abs(path["kappa"][ahead:ahead + 200]).max()
        print(f"  {a:5.0f}-{b:5.0f} m from {v[i0] * 3.6:.0f} to {v[i1] * 3.6:.0f} km/h; "
              f"tightest bend in the next 200 m R={1 / max(k, 1e-4):.0f} m")
    off_line = segments((np.abs(c.offset) > 0.5).values & (c.n_tracks == 0).values, s, 20)
    print(f"off the racing line (|offset| > 0.5 m) with nothing perceived: {len(off_line)} stretches"
          + "".join(f"\n  {a:5.0f}-{b:5.0f} m, offset {c.offset[i0]:+.1f}..{c.offset[i1]:+.1f}" for a, b, i0, i1 in off_line))
    err = e - c.offset.values
    print(f"tracking error (actual - planned lateral): rms {np.sqrt(np.mean(err ** 2)):.2f} m, "
          f"max {np.abs(err).max():.2f} m at s={s[np.abs(err).argmax()]:.0f}")
    print(f"outside the band: {(c.out > 0.3).sum() * dt:.1f} s, max {c.out.max():.2f} m; "
          f"sideslip > 6 deg: {(np.abs(c.beta) > 0.1).sum() * dt:.1f} s; "
          f"a_lat {c.a_lat.iloc[0]:.1f} -> {c.a_lat.iloc[-1]:.1f} (min {c.a_lat.min():.1f})")

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(5, 2, width_ratios=[1, 1.6])
    ax = fig.add_subplot(gs[:, 0])
    xy = path["xy"]
    u = np.stack([-np.sin(path["yaw"]), np.cos(path["yaw"])], 1)
    ax.plot(*(xy + path["rel_lo"][:, None] * u).T, color="0.75", lw=0.8)
    ax.plot(*(xy + path["rel_hi"][:, None] * u).T, color="0.75", lw=0.8)
    ax.plot(*xy.T, color="0.5", lw=0.8, ls="--", label="racing line")
    sc = ax.scatter(c.x, c.y, c=v * 3.6, s=3, cmap="viridis", label="car (km/h)")
    plt.colorbar(sc, ax=ax, fraction=0.04)
    for p in meta.get("props", []):
        ax.plot(p["x"], p["y"], "rs", ms=3)
    for x in ev:
        if x.get("car") == args.car and x["kind"] == "collision":
            j = min(np.searchsorted(s, x["s"]), len(s) - 1)
            ax.plot(c.x[j], c.y[j], "kx", ms=10, mew=2)
    b = c[(c.brake > 0.2)]
    ax.scatter(b.x, b.y, s=6, color="red", label="braking")
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=7)
    ax.set_title("route (red squares: props, X: collisions)")

    a1 = fig.add_subplot(gs[0, 1])
    a1.plot(s, v * 3.6, label="v")
    a1.plot(s, v_t * 3.6, label="target", lw=0.8)
    a1.plot(s, v_ref * 3.6, label="profile", lw=0.8, ls="--")
    a1.set_ylabel("km/h")
    a1.legend(fontsize=7)
    a2 = fig.add_subplot(gs[1, 1], sharex=a1)
    a2.plot(s, c.throttle, label="throttle")
    a2.plot(s, -c.brake, label="-brake")
    a2.plot(s, c.steer, label="steer", lw=0.8)
    a2.legend(fontsize=7)
    a3 = fig.add_subplot(gs[2, 1], sharex=a1)
    a3.fill_between(path["s"], path["rel_lo"], path["rel_hi"], color="0.9", label="band")
    a3.plot(s, e, label="actual lateral")
    a3.plot(s, c.offset, label="planned offset", lw=0.8)
    a3.set_ylabel("m (right +)")
    a3.legend(fontsize=7)
    a4 = fig.add_subplot(gs[3, 1], sharex=a1)
    a4.plot(s, np.degrees(c.beta), label="sideslip (deg)")
    a4.plot(s, c.a_lat, label="a_lat estimate")
    a4.legend(fontsize=7)
    a5 = fig.add_subplot(gs[4, 1], sharex=a1)
    a5.plot(path["s"], path["kappa"], label="curvature")
    a5.plot(s, c.n_threats / 50, label="threats/50", lw=0.8)
    a5.set_xlabel("s (m)")
    a5.legend(fontsize=7)
    out = args.out or os.path.join(args.run, f"report_{args.car}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=70)
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main()
