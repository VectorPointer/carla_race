"""Global route, racing line and speed profile (TSFS12 lectures 2, 5 and 6).

The route comes from CARLA's A* planner and is used as centre line. Lanes are ignored:
the racing line is optimized within the full road width (minimum curvature, quadratic
problem with lateral bounds). The speed profile is the maximum allowed by the lateral
limit (v^2 * |k| <= a_lat) and the acceleration/braking ramps; each driver computes its own
from the physical limits of its car (Driver._replan).
"""
import math
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline, UnivariateSpline
from scipy.spatial import cKDTree

_AGENTS = os.path.join(os.path.dirname(__file__), "..", "..", "PythonAPI", "carla")
if _AGENTS not in sys.path:
    sys.path.insert(0, os.path.abspath(_AGENTS))

from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402


class Path:
    """Dense path with arc length s, heading, curvature and height."""

    def __init__(self, xy, ds, z=None):
        self.ds = ds
        self.xy = xy
        self.z = np.zeros(len(xy)) if z is None else z
        d = np.diff(xy, axis=0)
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
        self.yaw = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
        self.kappa = self._curvature()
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
        p.rel_lo, p.rel_hi = d["rel_lo"], d["rel_hi"]
        p.ds = float(np.median(np.diff(p.s))) if len(p.s) > 1 else 1.0
        return p

    def truncated(self, length):
        """Short copy ending at `length` metres (a finish line for quick benchmark runs)."""
        n = max(2, int(np.searchsorted(self.s, length, side="right")))
        p = Path(self.xy[:n].copy(), self.ds, self.z[:n].copy())
        p.rel_lo, p.rel_hi = self.rel_lo[:n].copy(), self.rel_hi[:n].copy()
        return p

    def __len__(self):
        return len(self.s)

    def nearest(self, x, y, hint=0, window=80):
        """Index of the closest point, searching around `hint` (monotonic progress)."""
        lo, hi = max(0, hint - 10), min(len(self), hint + window)
        d = np.hypot(self.xy[lo:hi, 0] - x, self.xy[lo:hi, 1] - y)
        return lo + int(np.argmin(d))

    def nearest_many(self, pts, lo, hi):
        """Closest path index of many points (N, 2) among the window [lo, hi) only, and whether the
        window holds any path point.

        The search must stay in the window: the route often passes twice through the same place (a
        crossing, or the same road in both directions), and a point nearer to the other pass would be
        assigned to it and then discarded as outside the window, so obstacles lying on that side
        of the road (a barrier at +1 m of this pass, +0.3 m of the other) were never seen."""
        lo, hi = max(int(lo), 0), min(int(hi), len(self))
        if hi - lo < 2:
            return np.full(len(pts), max(lo, 0)), np.zeros(len(pts), bool)
        _, j = cKDTree(self.xy[lo:hi]).query(pts)
        return j + lo, np.ones(len(pts), bool)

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

    def offset_xy(self, idx, offset):
        """Path points shifted laterally by `offset` m (positive = right of the driving direction)."""
        yaw = self.yaw[idx]
        return np.stack([self.xy[idx, 0] - np.sin(yaw) * offset,
                         self.xy[idx, 1] + np.cos(yaw) * offset], axis=-1)


REF_TOL = 1.0      # m, rms deviation of the reference from the middle of the road
BOUND_SLOPE = 0.12  # max change of the lateral bounds per metre of path (~7 deg)


def _smooth_bounds(lo, hi, ds, slope=BOUND_SLOPE):
    """Make the lateral bounds Lipschitz in s by shrinking the room only.

    The road width changes abruptly (merge lanes, junctions). A trajectory that is clipped to such
    bounds jumps sideways within a metre, a kink the car cannot follow. Bounds that open and close
    gradually keep every clipped offset line smooth, and never exceed the real road.
    """
    lo, hi = lo.copy(), hi.copy()
    m = slope * ds
    for i in range(1, len(lo)):  # forward pass
        hi[i], lo[i] = min(hi[i], hi[i - 1] + m), max(lo[i], lo[i - 1] - m)
    for i in range(len(lo) - 2, -1, -1):  # backward pass
        hi[i], lo[i] = min(hi[i], hi[i + 1] + m), max(lo[i], lo[i + 1] - m)
    return lo, hi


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


def plan(world, route, p=None, ds=1.0, margin=1.5, same_dir_only=False, racing_line=True, debug=None):
    """Racing line over `route` (CARLA list of (waypoint, option)) using the full road width.
    `p` (driver.Params) is not used: the speed profile belongs to each driver.

    margin: minimum distance from the car axis to the road edge (half width + clearance).
    debug: optional dict that receives the intermediate results of every step (to draw them).
    """
    if len(route) < 2:
        raise RuntimeError("route too short to plan a racing line")
    # Reference = middle of the road, from the road edges of every waypoint (each with its own lane
    # heading). The lane centres of the A* route are not usable as reference: the route changes lane
    # with sideways jumps of up to several lanes in a few metres, where a polyline through them turns
    # by up to 90 deg and the lateral bounds measured across it are garbage. The edges do not jump.
    loc = np.array([[wp.transform.location.x, wp.transform.location.y, wp.transform.location.z]
                    for wp, _ in route])
    hdg = np.radians([wp.transform.rotation.yaw for wp, _ in route])
    nrm = np.stack([-np.sin(hdg), np.cos(hdg)], axis=1)  # right of the lane direction
    ext = np.array([_road_extents(wp, same_dir_only) for wp, _ in route])  # (left, right)
    left, right = loc[:, :2] - ext[:, :1] * nrm, loc[:, :2] + ext[:, 1:] * nrm
    mid = 0.5 * (left + right)
    if debug is not None:
        debug.update(nodes=loc[:, :2].copy(), node_hdg=hdg, extents=ext, node_left=left.copy(),
                     node_right=right.copy(), node_mid=mid.copy())
    keep = np.concatenate([[True], np.hypot(*np.diff(mid, axis=0).T) > 1e-3])
    mid, left, right, zs = mid[keep], left[keep], right[keep], loc[keep, 2]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(mid, axis=0).T))])
    if s[-1] < 10.0:
        raise RuntimeError(f"route too short ({s[-1]:.1f} m) to plan a racing line")
    s_new = np.arange(0.0, s[-1], ds)
    rs = lambda a: np.stack([np.interp(s_new, s, a[:, 0]), np.interp(s_new, s, a[:, 1])], axis=1)
    xy, left, right = rs(mid), rs(left), rs(right)
    if debug is not None:
        debug.update(mid_raw=xy.copy(), edge_left=left.copy(), edge_right=right.copy(), s_mid=s_new.copy())
    # the middle still steps sideways where lanes appear or end on one side: replace it with a
    # smoothing spline that stays within ~REF_TOL of it (steps go, real bends stay), then measure the
    # edges across that reference
    smooth = len(s_new) * REF_TOL ** 2
    xy = np.stack([UnivariateSpline(s_new, xy[:, i], k=3, s=smooth)(s_new) for i in (0, 1)], axis=1)
    z = np.interp(s_new, s, zs)
    center = Path(xy, ds, z)
    if debug is not None:
        debug.update(reference=xy.copy(), reference_s=center.s.copy(), reference_kappa=center.kappa.copy())
    u = np.stack([-np.sin(center.yaw), np.cos(center.yaw)], axis=1)
    # bounds from the real edges only: where the smoothed reference runs off a narrowing road the
    # band does not contain it (forcing it in pulled the line off the road)
    lo = np.sum((left - xy) * u, axis=1) + margin   # left = negative
    hi = np.sum((right - xy) * u, axis=1) - margin
    # CARLA's edges step out or in by a whole lane where lanes appear or end; a min-curvature line
    # would kink into each step. Open and close the band gradually (shrinking it only).
    if debug is not None:
        debug.update(lo_raw=lo.copy(), hi_raw=hi.copy())
    lo, hi = _smooth_bounds(lo, hi, ds)
    if debug is not None:
        debug.update(lo_smooth=lo.copy(), hi_smooth=hi.copy())
    narrow = lo > hi  # road narrower than twice the margin: its middle
    lo[narrow] = hi[narrow] = 0.5 * (lo[narrow] + hi[narrow])
    if not racing_line:
        center.rel_lo, center.rel_hi = _smooth_bounds(np.minimum(lo, 0.0), np.maximum(hi, 0.0), ds)
        return center

    # optimization step: ~2 m, coarser on long routes to bound the dense QP (<= 1500 vars)
    opt_ds = max(2.0, center.s[-1] / 1500.0)
    k = max(1, int(round(opt_ds / ds)))
    idx = np.unique(np.append(np.arange(0, len(xy), k), len(xy) - 1))
    n_c = _min_curvature_offsets(xy[idx], center.yaw[idx], lo[idx], hi[idx])
    if debug is not None:
        debug.update(qp_idx=idx.copy(), qp_offsets=n_c.copy())
    # The optimal nodes are smooth, but the dense centre line is not (straight segments between
    # waypoints, lane changes of the A* route, junction joints): adding an interpolated offset to it
    # brings its kinks back. Interpolate the optimal points themselves with a cubic spline instead.
    u_c = np.stack([-np.sin(center.yaw[idx]), np.cos(center.yaw[idx])], axis=1)
    pts_c = xy[idx] + n_c[:, None] * u_c
    keep = np.concatenate([[True], np.hypot(*np.diff(pts_c, axis=0).T) > 1e-3])
    pts_c, n_c, s_c = pts_c[keep], n_c[keep], center.s[idx][keep]
    t_c = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts_c, axis=0).T))])  # ~arc length
    t = np.arange(0.0, t_c[-1], ds)
    line = np.stack([CubicSpline(t_c, pts_c[:, 0])(t), CubicSpline(t_c, pts_c[:, 1])(t)], axis=1)
    sc = np.interp(t, t_c, s_c)  # matching position along the centre line
    n = np.interp(t, t_c, n_c)
    lo, hi = np.interp(sc, center.s, lo), np.interp(sc, center.s, hi)
    path = Path(line, ds, np.interp(sc, center.s, z))
    # room on each side of the line, opening and closing gradually
    path.rel_lo, path.rel_hi = _smooth_bounds(np.minimum(lo - n, 0.0), np.maximum(hi - n, 0.0), ds)
    if debug is not None:
        debug.update(qp_points=pts_c.copy(), line_ref_s=sc.copy(), line_offsets=n.copy())
    return path
