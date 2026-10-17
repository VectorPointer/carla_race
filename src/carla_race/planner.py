"""Global route, racing line and speed profile (TSFS12 lectures 2, 5 and 6).

The route comes from CARLA's A* planner and is used as centre line. Lanes are ignored:
the racing line is optimized within the full road width (minimum curvature, quadratic
problem with lateral bounds). The speed profile is the maximum allowed by the lateral
limit (v^2 * |k| <= a_lat) and the acceleration/braking ramps.
"""
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

_AGENTS = os.path.join(os.path.dirname(__file__), "..", "..", "PythonAPI", "carla")
if _AGENTS not in sys.path:
    sys.path.insert(0, os.path.abspath(_AGENTS))

from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402


class Path:
    """Dense path with arc length s, heading, curvature, height and speed profile."""

    def __init__(self, xy, ds, z=None):
        self.ds = ds
        self.xy = xy
        self.z = np.zeros(len(xy)) if z is None else z
        d = np.diff(xy, axis=0)
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
        self.yaw = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
        self.kappa = self._curvature()
        self.v_ref = None
        # bounds of the lateral offset w.r.t. this line (positive = right in CARLA)
        self.rel_lo = np.zeros(len(self.s))
        self.rel_hi = np.zeros(len(self.s))

    def _curvature(self):
        # k = d(yaw)/ds, smoothed with a ~6 m moving average to avoid noise
        k = np.gradient(self.yaw, self.s)
        w = max(1, int(round(6.0 / self.ds)))
        kernel = np.ones(2 * w + 1) / (2 * w + 1)
        return np.convolve(np.pad(k, w, mode="edge"), kernel, mode="valid")

    @classmethod
    def from_npz(cls, fname):
        """Load a cached path (path.npz from a previous run): skips route planning."""
        d = np.load(fname)
        p = cls.__new__(cls)
        p.xy, p.s, p.z = d["xy"], d["s"], d["z"]
        p.yaw, p.kappa = d["yaw"], d["kappa"]
        p.rel_lo, p.rel_hi, p.v_ref = d["rel_lo"], d["rel_hi"], d["v_ref"]
        p.ds = float(np.median(np.diff(p.s))) if len(p.s) > 1 else 1.0
        return p

    def truncated(self, length):
        """Short copy ending at `length` metres (a finish line for quick benchmark runs)."""
        n = max(2, int(np.searchsorted(self.s, length, side="right")))
        p = Path(self.xy[:n].copy(), self.ds, self.z[:n].copy())
        p.rel_lo, p.rel_hi = self.rel_lo[:n].copy(), self.rel_hi[:n].copy()
        p.v_ref = self.v_ref[:n].copy() if self.v_ref is not None else None
        return p

    def __len__(self):
        return len(self.s)

    def nearest(self, x, y, hint=0, window=80):
        """Index of the closest point, searching around `hint` (monotonic progress)."""
        lo, hi = max(0, hint - 10), min(len(self), hint + window)
        d = np.hypot(self.xy[lo:hi, 0] - x, self.xy[lo:hi, 1] - y)
        return lo + int(np.argmin(d))

    def nearest_many(self, pts, lo, hi):
        """Closest path index of many points (N, 2) and whether it lies in the window [lo, hi)."""
        if getattr(self, "_tree", None) is None:
            self._tree = cKDTree(self.xy)
        _, j = self._tree.query(pts)
        return j, (j >= lo) & (j < hi)

    def profile(self, v_top, a_lat, a_acc, a_brk, v_end=0.0):
        """Maximum speed profile: v^2|k| <= a_lat, braking a_brk and acceleration a_acc,
        which may be a function of speed (engine curve)."""
        acc = a_acc if callable(a_acc) else (lambda v: a_acc)
        v = np.minimum(v_top, np.sqrt(a_lat / np.maximum(np.abs(self.kappa), 1e-4)))
        v[-1] = min(v[-1], v_end)
        ds = np.diff(self.s)
        for i in range(len(v) - 2, -1, -1):  # braking ahead of time
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_brk * ds[i]))
        for i in range(1, len(v)):  # acceleration limit
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * float(acc(v[i - 1])) * ds[i - 1]))
        return v

    def speed_profile(self, v_top, a_lat, a_acc, a_brk, v_end=0.0):
        self.v_ref = self.profile(v_top, a_lat, a_acc, a_brk, v_end)
        return self.v_ref

    def offset_xy(self, idx, offset):
        """Path points shifted laterally by `offset` m (positive = right of the driving direction)."""
        yaw = self.yaw[idx]
        return np.stack([self.xy[idx, 0] - np.sin(yaw) * offset,
                         self.xy[idx, 1] + np.cos(yaw) * offset], axis=-1)


def _road_extents(wp, same_dir_only):
    """Distances (left, right) from the centre of the lane of `wp` to the road edges."""
    import carla
    ext = []
    for side in ("left", "right"):
        d, w = wp.lane_width / 2, wp
        for _ in range(12):
            same = w.lane_id * wp.lane_id > 0
            # when crossing into an opposite-direction lane, the route's "left" is its "right"
            nxt = (w.get_left_lane() if (side == "left") == same else w.get_right_lane())
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            if same_dir_only and nxt.lane_id * wp.lane_id < 0:
                break
            d += nxt.lane_width
            w = nxt
        ext.append(d)
    return ext


def _min_curvature_offsets(xy, yaw, lo, hi, fix=5):
    """Lateral offsets n_i (lo <= n <= hi) that minimize the curvature of the racing line.

    p_i = c_i + n_i u_i is linear in n, so |D2 p|^2 (second difference) is quadratic: a bounded
    QP solved by an active-set method. The first and last `fix` points stay on the centre line.
    """
    N = len(xy)
    u = np.stack([-np.sin(yaw), np.cos(yaw)], axis=1)
    D = np.zeros((N - 2, N))
    r = np.arange(N - 2)
    D[r, r], D[r, r + 1], D[r, r + 2] = 1.0, -2.0, 1.0
    A = np.vstack([D * u[:, 0], D * u[:, 1]])
    b = -np.concatenate([D @ xy[:, 0], D @ xy[:, 1]])
    H = A.T @ A + 1e-4 * np.eye(N)
    g = A.T @ b
    lo, hi = lo.copy(), hi.copy()
    lo[:fix] = lo[-fix:] = hi[:fix] = hi[-fix:] = 0.0
    n = np.zeros(N)
    fixed = np.zeros(N, bool)
    fixed[:fix] = fixed[-fix:] = True
    for _ in range(60):
        free = ~fixed
        rhs = g[free] - H[np.ix_(free, fixed)] @ n[fixed]
        n[free] = np.linalg.solve(H[np.ix_(free, free)], rhs)
        viol = free & ((n < lo) | (n > hi))
        if viol.any():
            n[viol] = np.clip(n[viol], lo[viol], hi[viol])
            fixed |= viol
            continue
        grad = H @ n - g  # release bounds whose gradient points inwards
        rel = fixed & (((n >= hi - 1e-9) & (grad > 1e-9)) | ((n <= lo + 1e-9) & (grad < -1e-9)))
        rel[:fix] = rel[-fix:] = False
        if not rel.any():
            break
        fixed &= ~rel
    return np.clip(n, lo, hi)


def long_route(world, start_loc, length, rng, min_leg=300.0):
    """Chain A* legs towards random spawn points until exceeding `length` metres."""
    grp = GlobalRoutePlanner(world.get_map(), 2.0)
    spawns = world.get_map().get_spawn_points()
    route, total, cur = [], 0.0, start_loc
    for _ in range(50):
        far = [p.location for p in spawns if p.location.distance(cur) > min_leg]
        if not far:
            break
        leg = grp.trace_route(cur, rng.choice(far))
        if len(leg) < 10:
            continue
        pts = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in leg])
        route += leg if not route else leg[1:]
        total += float(np.hypot(*np.diff(pts, axis=0).T).sum())
        cur = leg[-1][0].transform.location
        if total >= length:
            break
    if not route:
        raise RuntimeError("A* could not find a route from the start; try another --start")
    return route


def plan(world, route, p, ds=1.0, margin=1.5, same_dir_only=False, racing_line=True):
    """Racing line over `route` (CARLA list of (waypoint, option)) using the full road width,
    with a speed profile from the parameters `p` (driver.Params).

    margin: minimum distance from the car axis to the road edge (half width + clearance).
    """
    if len(route) < 2:
        raise RuntimeError("route too short to plan a racing line")
    pts = np.array([[wp.transform.location.x, wp.transform.location.y] for wp, _ in route])
    zs = np.array([wp.transform.location.z for wp, _ in route])
    ext = np.array([_road_extents(wp, same_dir_only) for wp, _ in route])  # (left, right)
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-3])
    pts, zs, ext = pts[keep], zs[keep], ext[keep]
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 10.0:
        raise RuntimeError(f"route too short ({s[-1]:.1f} m) to plan a racing line")
    s_new = np.arange(0.0, s[-1], ds)
    xy = np.stack([np.interp(s_new, s, pts[:, 0]), np.interp(s_new, s, pts[:, 1])], axis=1)
    lo = -np.maximum(np.interp(s_new, s, ext[:, 0]) - margin, 0.0)  # left = negative
    hi = np.maximum(np.interp(s_new, s, ext[:, 1]) - margin, 0.0)
    z = np.interp(s_new, s, zs)
    center = Path(xy, ds, z)
    if not racing_line:
        center.rel_lo, center.rel_hi = lo, hi
        center.speed_profile(p.v_top, p.a_lat, p.a_acc, p.a_brk)
        return center

    # optimization step: ~2 m, coarser on long routes to bound the dense QP (<= 1500 vars)
    opt_ds = max(2.0, center.s[-1] / 1500.0)
    k = max(1, int(round(opt_ds / ds)))
    idx = np.unique(np.append(np.arange(0, len(xy), k), len(xy) - 1))
    n_c = _min_curvature_offsets(xy[idx], center.yaw[idx], lo[idx], hi[idx])
    n = np.clip(np.interp(np.arange(len(xy)), idx, n_c), lo, hi)
    u = np.stack([-np.sin(center.yaw), np.cos(center.yaw)], axis=1)
    path = Path(xy + n[:, None] * u, ds, z)
    path.rel_lo, path.rel_hi = lo - n, hi - n  # remaining room on each side of the line
    path.speed_profile(p.v_top, p.a_lat, p.a_acc, p.a_brk)
    return path
