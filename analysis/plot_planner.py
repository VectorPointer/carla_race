"""Figures that explain how the planner works, drawn from the real CARLA map and the route of a race.

  python3 analysis/plot_planner.py [--port 2000] [--seed 1] [--racers 3] [--out docs/img]

Needs a CARLA server (only map queries: it does not tick or change the world). The route is the one
race.py builds for the same --seed/--racers; every figure comes from the intermediate results that
carla_race.planner.plan returns in its `debug` dict, so they show the actual algorithm.

  ruta_astar.svg      A* route over the road network, coloured by distance
  ancho_carretera.svg how the width of the road is measured from a route node
  linea_carrera.svg   lateral offset of the racing line inside the band
  resultado.svg       final racing line coloured by speed
"""
import argparse
import os
import random
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import carla  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"  # keep text as text in the SVG
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from carla_race.planner import long_route, plan  # noqa: E402

C_ROAD, C_ROUTE, C_REF, C_BAND, C_LINE = "#9aa0a6", "#d93025", "#1a73e8", "#34a853", "#d93025"


def repeated(xy, s, radius=3.0, gap=40.0):
    """Points of the route that retrace a stretch driven more than `gap` metres earlier."""
    tree = cKDTree(xy)
    mask = np.zeros(len(xy), bool)
    for i, js in enumerate(tree.query_ball_point(xy, radius)):
        js = np.asarray(js)
        if js.size and np.any(s[js] < s[i] - gap):
            mask[i] = True
    return mask


def runs(mask):
    """Contiguous slices of True values, extended by one point at each end."""
    idx = np.nonzero(mask)[0]
    if not idx.size:
        return []
    br = np.nonzero(np.diff(idx) > 1)[0]
    starts, ends = np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]]
    return [slice(max(0, a - 1), min(len(mask), b + 2)) for a, b in zip(starts, ends)]


def lane_bands(wp):
    """(lo, hi, role) bands across the road, from the route lane outwards, as _road_extents walks them."""
    import carla
    w0 = wp.lane_width
    bands = [(-w0 / 2, w0 / 2, "route")]
    for side, sign in (("left", -1), ("right", 1)):
        d, w = w0 / 2, wp
        for _ in range(12):
            same = w.lane_id * wp.lane_id > 0
            nxt = (w.get_left_lane() if (side == "left") == same else w.get_right_lane())
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            lo, hi = (d, d + nxt.lane_width) if sign > 0 else (-d - nxt.lane_width, -d)
            bands.append((lo, hi, "same" if same else "opposite"))
            d += nxt.lane_width
            w = nxt
    return bands


def shifted(xy, r, amount, ramp=10):
    """Points of one run moved sideways (ramped in and out) to draw a second pass beside the first."""
    p = xy[r]
    if len(p) < 3:
        return p
    d = np.gradient(p, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    n /= np.maximum(np.hypot(n[:, 0], n[:, 1])[:, None], 1e-9)
    w = np.ones(len(p))
    k = min(ramp, len(p) // 2)
    if k:
        w[:k] = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, k))
        w[-k:] = w[:k][::-1]
    return p + amount * w[:, None] * n


def style(ax, title):
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    # CARLA's y axis points to the right of x: flip it so that the map looks as seen from above
    ax.invert_yaxis()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--map", default="Town04")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--racers", type=int, default=3)
    ap.add_argument("--length", type=float, default=5000.0)
    ap.add_argument("--s0", type=float, default=None,
                    help="start of the stretch to zoom on (m); default: around the first lane change of the route")
    ap.add_argument("--s1", type=float, default=None, help="end of the stretch (m)")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "img"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import race  # grid / rearmost, to build the same route as race.py
    client = carla.Client(args.host, args.port)
    client.set_timeout(180.0)
    world = client.get_world()
    if not world.get_map().name.endswith(args.map):
        world = client.load_world(args.map)
    cmap = world.get_map()
    rng = random.Random(args.seed)
    spawns = cmap.get_spawn_points()
    a = rng.choice(spawns)
    slots = race.grid(world, a, args.racers + 4)
    back = race.rearmost(slots[:args.racers], a)
    route = long_route(world, back.location, args.length, rng)
    dbg = {}
    path = plan(world, route, debug=dbg)
    wps = np.array([[w.transform.location.x, w.transform.location.y] for w in cmap.generate_waypoints(3.0)])
    print(f"route {path.s[-1]:.0f} m, {len(route)} A* nodes")

    # arc length of every A* node along the route (the route can pass twice through the same place,
    # so the nodes of a stretch are chosen by arc length, never by proximity)
    nodes = dbg["nodes"]
    node_s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(dbg["node_mid"], axis=0).T))])
    if args.s0 is None:
        # the A* route changes lane (here: jumps of several lanes): the left/right distances flip
        jump = np.nonzero(np.abs(np.diff(dbg["extents"][:, 0])) > 3.0)[0]
        jump = jump[node_s[jump] > 300.0]
        centre = node_s[jump[0]] if len(jump) else 0.5 * node_s[-1]
        args.s0, args.s1 = max(centre - 70.0, 0.0), centre + 90.0
        print(f"zoom stretch s = {args.s0:.0f} .. {args.s1:.0f} m (first lane change of the route)")
    s_ref = dbg["reference_s"]
    z = (s_ref >= args.s0) & (s_ref <= args.s1)
    ref_z = dbg["reference"][z]

    # A* route over the road network
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.plot(wps[:, 0], wps[:, 1], ".", color="#e3e5e8", ms=1.2, zorder=0)
    segs = np.stack([nodes[:-1], nodes[1:]], 1)
    # white casing first: the route stays readable over the grey waypoint cloud and the dark end
    # of the colour map
    ax.add_collection(LineCollection(segs, colors="white", lw=5.0, zorder=2))
    lc = LineCollection(segs, array=0.5 * (node_s[:-1] + node_s[1:]) / 1000.0, cmap="turbo", lw=2.6, zorder=3)
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, fraction=0.04, label="distance along the route (km)")
    # stretches driven twice: draw the later pass beside the first (shifted only for the figure),
    # dashed and with its own colour, so neither pass hides the other
    for k, r in enumerate(runs(repeated(nodes, node_s))):
        q = shifted(nodes, r, 2.0 if k % 2 == 0 else -2.0)
        ax.plot(q[:, 0], q[:, 1], ls=(0, (4, 2)), color="white", lw=4.0, zorder=4)
        ax.plot(q[:, 0], q[:, 1], ls=(0, (4, 2)), color=C_REF, lw=1.8, zorder=5)
    ax.plot([], [], "-", color=C_ROUTE, lw=2.4, label=f"A* route ({len(route)} nodes, {path.s[-1] / 1000:.1f} km)")
    ax.plot([], [], "--", color=C_REF, lw=1.8, label="later pass (shifted for visibility)")
    ax.plot(*nodes[0], "go", ms=9, label="start", zorder=6)
    ax.plot(*nodes[-1], "ks", ms=8, label="finish", zorder=6)
    ax.legend(fontsize=8, loc="best")
    style(ax, "Town04: the map is a lane graph and A* chooses the route")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "ruta_astar.svg"))
    plt.close(fig)

    # road width: from the lane of a route node, add the adjacent Driving lanes outwards
    ns = np.nonzero((node_s >= args.s0) & (node_s <= args.s1))[0]
    left, right = dbg["node_left"][ns], dbg["node_right"][ns]
    pts = np.vstack([left, right, nodes[ns]])
    pad = 0.15 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
    box = (pts[:, 0].min() - pad, pts[:, 0].max() + pad, pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    picks = ns[np.linspace(0, len(ns) - 1, 3).astype(int)]
    left_all, right_all = dbg["node_left"], dbg["node_right"]

    fig = plt.figure(figsize=(16, 7))
    g = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
    ax0, ax1 = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    inside = ((wps[:, 0] > box[0]) & (wps[:, 0] < box[1]) & (wps[:, 1] > box[2]) & (wps[:, 1] < box[3]))
    ax0.plot(wps[inside, 0], wps[inside, 1], ".", color="#e3e5e8", ms=2, zorder=0)
    ax0.plot(left[:, 0], left[:, 1], "-", color="k", lw=1.0, label="left edge")
    ax0.plot(right[:, 0], right[:, 1], "-", color="#6a1b9a", lw=1.0, label="right edge")
    ax0.plot(nodes[ns, 0], nodes[ns, 1], "o", color=C_ROUTE, ms=2.5, label="A* route nodes")
    for tag, i in zip("ABC", picks):
        ax0.plot([left_all[i, 0], right_all[i, 0]], [left_all[i, 1], right_all[i, 1]],
                 "-", color="#e8710a", lw=2.2, zorder=4)
        ax0.plot(nodes[i, 0], nodes[i, 1], "o", color="#e8710a", ms=5, zorder=5)
        ax0.annotate(f"{tag}: {dbg['extents'][i].sum():.1f} m", (nodes[i, 0], nodes[i, 1]),
                     xytext=(10, 10), textcoords="offset points", fontsize=9, weight="bold",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", alpha=0.9), zorder=6)
    mid = picks[1]
    yaw = dbg["node_hdg"][mid]
    nrm = np.array([-np.sin(yaw), np.cos(yaw)])
    bands_mid = lane_bands(route[mid][0])
    for off in sorted({b for lo_, hi_, _ in bands_mid for b in (lo_, hi_)}):
        ax0.plot(*(nodes[mid] + off * nrm), "|", color="0.35", ms=9, mew=1.2, zorder=4)
    for target in (left_all[mid], right_all[mid]):
        ax0.annotate("", xy=target, xytext=nodes[mid],
                     arrowprops=dict(arrowstyle="->", color="#e8710a", lw=1.3, shrinkA=0, shrinkB=0), zorder=3)
    ax0.quiver(nodes[mid, 0], nodes[mid, 1], np.cos(yaw), np.sin(yaw),
               color=C_ROUTE, scale=35, width=0.006, zorder=5)
    ax0.text(0.01, 0.01,
             "From the route node (orange dot), walk the adjacent Driving lanes\n"
             "to the left and right. Each lane adds its width; stop when the\n"
             "next lane is not Driving. Ticks: lane boundaries of section B.",
             transform=ax0.transAxes, fontsize=8, va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9), zorder=7)
    ax0.legend(fontsize=8, loc="upper right")
    style(ax0, "Road width at three nodes of the route (cross-sections A, B, C)")
    ax0.set_xlim(box[0], box[1])
    ax0.set_ylim(box[2], box[3])

    colours = {"route": "#d93025", "same": "#1a73e8", "opposite": "#f9ab00"}
    all_bands = {tag: lane_bands(route[i][0]) for tag, i in zip("ABC", picks)}
    xlo = min(b[0] for bands in all_bands.values() for b in bands)
    xhi = max(b[1] for bands in all_bands.values() for b in bands)
    for row, (tag, i) in enumerate(zip("ABC", picks)):
        y = 2 - row
        bands = all_bands[tag]
        for lo_, hi_, role in bands:
            ax1.add_patch(Rectangle((lo_, y - 0.28), hi_ - lo_, 0.56, facecolor=colours[role],
                                    edgecolor="white", lw=0.8, alpha=0.9))
            if hi_ - lo_ > 0.9:
                ax1.text(0.5 * (lo_ + hi_), y, f"{hi_ - lo_:.1f}", ha="center", va="center", fontsize=8)
        ext_l, ext_r = dbg["extents"][i]
        for x, lab in ((-ext_l, f"L {ext_l:.1f} m"), (ext_r, f"R {ext_r:.1f} m")):
            ax1.annotate("", xy=(x, y - 0.52), xytext=(0, y - 0.52),
                         arrowprops=dict(arrowstyle="<->", color="k", lw=0.9))
            ax1.text(0.5 * x, y - 0.72, lab, ha="center", va="top", fontsize=8)
        ax1.text(xlo - 0.6, y, tag, ha="right", va="center", fontsize=11, weight="bold")
        ax1.text(xhi + 0.6, y, f"{ext_l + ext_r:.1f} m", ha="left", va="center", fontsize=9,
                 color="#e8710a", weight="bold")
    ax1.axvline(0, color="k", lw=0.8, ls="--", alpha=0.6)
    ax1.text(0, 2.65, "route\nlane centre", ha="center", va="bottom", fontsize=8, color="0.3")
    ax1.set_xlim(xlo - 2.2, xhi + 2.2)
    ax1.set_ylim(-1.55, 2.85)
    ax1.set_yticks([2, 1, 0], ["A", "B", "C"])
    ax1.set_xlabel("lateral offset from the route node (m, right +)")
    ax1.set_title("Width = ½ route lane + each neighbouring Driving lane\n"
                  "(total shown on the right)", fontsize=10)
    ax1.legend(handles=[Patch(fc=colours[k], label=v) for k, v in
                        (("route", "route lane"), ("same", "same-direction lane"), ("opposite", "opposite-direction lane"))],
               fontsize=8, loc="lower left", ncol=3, frameon=False)
    ax1.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "ancho_carretera.svg"))
    plt.close(fig)

    # lateral offset of the racing line
    lz = np.zeros(len(path.s), bool)
    # match the stretch on the racing line through the closest point to the reference stretch
    tree = cKDTree(path.xy)
    first = tree.query(ref_z[0])[1]
    last = tree.query(ref_z[-1])[1]
    lz[min(first, last):max(first, last) + 1] = True
    fig, (axm, ax) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw=dict(width_ratios=[1.15, 1]))
    # full route, without zoom, to locate the stretch whose lateral offset is plotted on the right
    axm.plot(wps[:, 0], wps[:, 1], ".", color="#e3e5e8", ms=1.2, zorder=0)
    axm.plot(path.xy[:, 0], path.xy[:, 1], "-", color="0.6", lw=1.0, zorder=1, label="full racing line")
    axm.plot(path.xy[lz, 0], path.xy[lz, 1], "-", color=C_LINE, lw=2.8, zorder=2,
             label=f"stretch plotted (s = {args.s0:.0f}–{args.s1:.0f} m)")
    idx = np.nonzero(lz)[0]
    axm.plot(*path.xy[idx[0]], "o", color=C_LINE, ms=6, zorder=3)
    axm.plot(*path.xy[idx[-1]], "s", color=C_LINE, ms=6, zorder=3)
    axm.legend(fontsize=8, loc="best")
    style(axm, "Full route: the highlighted stretch is the one plotted on the right")

    n = dbg["line_offsets"]
    ref_i = np.clip(np.searchsorted(s_ref, dbg["line_ref_s"]), 0, len(s_ref) - 1)  # reference index of each line point
    ax.fill_between(path.s[lz], dbg["lo_smooth"][ref_i][lz], dbg["hi_smooth"][ref_i][lz], color=C_BAND, alpha=0.25, label="band")
    ax.plot(path.s[lz], n[lz], color=C_LINE, lw=1.6, label="line position relative to the reference")
    ax.set_xlabel("s (m)")
    ax.set_ylabel("m (right +)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Uses the full width: opens on entry and cuts the corner", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "linea_carrera.svg"))
    plt.close(fig)

    # speed profile, step by step (same three passes as Path.profile)
    a_lat, a_brk, v_top = 9.0, 8.0, 70.0
    acc = lambda v: np.maximum(7.0 - 0.07 * v, 0.5)
    kappa = np.abs(path.kappa)
    v1 = np.minimum(v_top, np.sqrt(a_lat / np.maximum(kappa, 1e-4)))
    v2 = v1.copy()
    ds_ = np.diff(path.s)
    for i in range(len(v2) - 2, -1, -1):
        v2[i] = min(v2[i], np.sqrt(v2[i + 1] ** 2 + 2 * a_brk * ds_[i]))
    v3 = v2.copy()
    v3[0] = min(v3[0], 0.0)
    for i in range(1, len(v3)):
        v3[i] = min(v3[i], np.sqrt(v3[i - 1] ** 2 + 2 * float(acc(v3[i - 1])) * ds_[i - 1]))

    # result: racing line coloured by speed
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(wps[:, 0], wps[:, 1], ".", color="#d7dadd", ms=1.5, zorder=0)
    pts = path.xy
    segs = np.stack([pts[:-1], pts[1:]], 1)
    lc = LineCollection(segs, array=v3[:-1] * 3.6, cmap="turbo", lw=2.5)
    ax.add_collection(lc)
    plt.colorbar(lc, ax=ax, fraction=0.04, label="km/h")
    style(ax, "Result: racing line coloured by the profile speed")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "resultado.svg"))
    plt.close(fig)
    print("figures in", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
