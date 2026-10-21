"""LiDAR perception: obstacles detected from the point clouds of five roof-mounted LiDARs.

Each LiDAR covers one sector with only the resolution it needs: a long-range front one (obstacles
far enough to brake from top speed), two at +-45 deg (curves, cars about to be overtaken) and two
short-range lateral ones (cars alongside). The car knows its own route and the road layout (map),
but nothing about the other actors: everything it knows about them comes from these sensors.
Pipeline for each frame:

1. points of every LiDAR -> world frame, using the pose of each sensor at the measurement;
2. world -> road frame (s along the route, e lateral), keeping only the road band;
3. ground removal by height above the road surface;
4. connected components on an (s, e) occupancy grid -> road-aligned boxes;
5. tracking: association with the predicted tracks and an alpha-beta filter. A LiDAR does not
   measure velocity, it is estimated from consecutive frames.

Occlusions, range, blind sectors, crests and point drop-off are real limitations of the driver.
"""
import math
import queue
from dataclasses import dataclass

import carla
import numpy as np
from scipy import ndimage


@dataclass
class LidarSpec:
    name: str
    yaw: float          # deg, mounting direction (positive = right)
    range: float        # m
    hfov: float         # deg, centred on `yaw`
    h_res: float        # deg, horizontal resolution
    channels: int
    upper_fov: float    # deg
    lower_fov: float    # deg


# front: narrow and dense around the horizon to see far; the others are coarser and shorter
SENSORS = (
    # 32 channels in 4.5 deg: a 0.8 m barrier at 90 m is under one 0.43 deg ring of the old 16 in
    # 6.5 deg, so far away it was hit by a single ring or none (the ground is only 29 m ahead of the
    # lowest beam, the side LiDARs see the road closer)
    LidarSpec("front", 0.0, 120.0, 50.0, 0.3, 32, 1.0, -3.5),
    LidarSpec("front_left", -45.0, 80.0, 50.0, 0.5, 16, 2.0, -12.0),
    LidarSpec("front_right", 45.0, 80.0, 50.0, 0.5, 16, 2.0, -12.0),
    LidarSpec("left", -90.0, 30.0, 60.0, 1.0, 16, 2.0, -20.0),
    LidarSpec("right", 90.0, 30.0, 60.0, 1.0, 16, 2.0, -20.0),
)


@dataclass
class LidarConfig:
    sensors: tuple = SENSORS
    dropoff: float = 0.1        # random fraction of lost points
    noise: float = 0.02         # m, range noise
    # detection
    h_min: float = 0.25         # m above the road: lower points are ground
    h_max: float = 2.8          # m: higher points are bridges, signs, trees
    ground_cell: tuple = (2.0, 1.5)  # m (along, lateral), cells of the local ground estimate
    ground_tol: float = 0.12    # m, max deviation of the local ground from the fitted road surface
    ground_near: float = 45.0   # m, the surface (height offset, banking) is fitted on cells this close
    ground_smooth: float = 0.3  # weight of the new fit in the running estimate
    band: float = 1.3           # m beyond the reachable band of the car axis (~road edge)
    cell: float = 0.6           # m, clustering grid
    min_pts: int = 2            # far objects get few points at these resolutions
    # tracking
    gate: float = 3.0           # m, max distance between a prediction and its new detection
    alpha: float = 0.7          # position gain
    beta: float = 0.25          # velocity gain
    max_miss: int = 4           # frames a track survives without detections (short occlusions)
    max_miss_static: int = 20   # same for a static object: it does not go anywhere, and losing it
                                # for a few scans made the driver drop and restart its manoeuvre
    # The centroid of a partly seen object jumps between scans (other faces, occlusion, parts that
    # cluster together or not), which the filter reads as motion. Whether an object moves is decided
    # from its net displacement over the last `static_win` s instead: below v_static it is static,
    # and a static object keeps the union of everything seen of it, so it does not shrink when only
    # a part is visible.
    v_static: float = 2.0       # m/s
    static_win: float = 1.0     # s

    @property
    def range(self):
        return max(x.range for x in self.sensors)


class Lidar:
    """The set of LiDARs of one car, fused into a single list of tracked obstacles."""

    def __init__(self, world, vehicle, path, dt, cfg=None):
        self.cfg = c = cfg or LidarConfig()
        self.path = path
        bpl = world.get_blueprint_library()
        bb = vehicle.bounding_box
        z = bb.location.z + bb.extent.z + 0.3  # on the roof
        self.sensors, self.queues, self.mounts = [], [], []
        for sp in c.sensors:
            bp = bpl.find("sensor.lidar.ray_cast")
            attrs = dict(range=sp.range, channels=sp.channels, upper_fov=sp.upper_fov, lower_fov=sp.lower_fov,
                         horizontal_fov=sp.hfov, rotation_frequency=1.0 / dt,  # a full sweep every tick
                         points_per_second=int(sp.channels * sp.hfov / sp.h_res / dt),
                         dropoff_general_rate=c.dropoff, noise_stddev=c.noise, role_name=sp.name)
            for k, v in attrs.items():
                bp.set_attribute(k, str(v))
            mount = carla.Transform(carla.Location(x=bb.location.x, z=z), carla.Rotation(yaw=sp.yaw))
            sensor = world.spawn_actor(bp, mount, attach_to=vehicle)
            q = queue.Queue()
            sensor.listen(q.put)
            self.sensors.append(sensor)
            self.queues.append(q)
            self.mounts.append(np.array(mount.get_matrix()))  # sensor -> vehicle frame
        self.own = (bb.location.x, bb.location.y, bb.extent.x + 0.3, bb.extent.y + 0.3)  # own body
        self.tracks, self.next_id, self.stamp = [], 0, None
        self.cloud = np.zeros((0, 3))   # last point cloud (world, subsampled) for visualization
        self.hits = np.zeros((0, 3))    # points classified as obstacles

    def destroy(self):
        for sensor in self.sensors:
            if sensor.is_alive:
                sensor.stop()
                sensor.destroy()

    @staticmethod
    def _latest(q, frame):
        """Newest measurement of a queue; in synchronous mode wait for the one of `frame`."""
        m = None
        while True:
            try:
                wait = frame is not None and (m is None or m.frame < frame)
                m = q.get(timeout=1.0) if wait else q.get_nowait()
            except queue.Empty:
                return m

    def _points(self, ms):
        """World points of all the measurements, without the hits on the own body."""
        ox, oy, ex, ey = self.own
        out = []
        for m, mount in ms:
            p = np.frombuffer(m.raw_data, dtype=np.float32).reshape(-1, 4)[:, :3].astype(float)
            pv = p @ mount[:3, :3].T + mount[:3, 3]  # vehicle frame
            p = p[(np.abs(pv[:, 0] - ox) > ex) | (np.abs(pv[:, 1] - oy) > ey)]
            M = np.array(m.transform.get_matrix())
            out.append(p @ M[:3, :3].T + M[:3, 3])
        return np.concatenate(out) if out else np.zeros((0, 3))

    # ---------- detection ----------
    def _detect(self, ms, ego_idx):
        c, path = self.cfg, self.path
        w = self._points(ms)
        self.cloud = w[::2]
        j, win = path.nearest_many(w[:, :2], ego_idx - 30, ego_idx + int(c.range / path.ds) + 30)
        yaw = path.yaw[j]
        dx, dy = w[:, 0] - path.xy[j, 0], w[:, 1] - path.xy[j, 1]
        s = path.s[j] + dx * np.cos(yaw) + dy * np.sin(yaw)
        e = -dx * np.sin(yaw) + dy * np.cos(yaw)
        road = win & (e > path.rel_lo[j] - c.band) & (e < path.rel_hi[j] + c.band)
        s, e, w, j = s[road], e[road], w[road], j[road]
        if len(s) < c.min_pts:
            self.hits = np.zeros((0, 3))
            return []
        # Local ground: lowest point of each road cell, bounded to a narrow band around the road
        # surface. The surface is the route height plus an offset and a lateral slope (banking)
        # fitted every scan on the nearby cells, where the road itself is seen. Far away the
        # LiDAR hits the ground only every tens of metres, so a low obstacle (barrier, cone) fills
        # whole cells and its own lowest point would be taken for the ground: the band is what
        # keeps it visible (with a loose band, a 0.8 m barrier was only seen closer than 50 m).
        ci = ((s - s.min()) / c.ground_cell[0]).astype(int)
        ce = ((e - e.min()) / c.ground_cell[1]).astype(int)
        flat = ci * (ce.max() + 1) + ce
        low = np.full(flat.max() + 1, np.inf)
        np.minimum.at(low, flat, w[:, 2])
        n = np.bincount(flat, minlength=len(low))
        used = n > 0
        cnt = np.maximum(n, 1)
        e_c = np.bincount(flat, weights=e, minlength=len(low)) / cnt
        z_c = np.bincount(flat, weights=path.z[j], minlength=len(low)) / cnt
        s_c = np.bincount(flat, weights=s, minlength=len(low)) / cnt
        near = used & (s_c < path.s[ego_idx] + c.ground_near)
        res = low - z_c
        k0, c0 = getattr(self, "surface", (0.0, 0.0))
        sel = near & (res > -0.4) & (res < 0.4)
        for tol in (0.4, 0.12, 0.08):  # trimmed fit: objects in the cells (res above the fit) drop out
            if sel.sum() >= 6 and np.ptp(e_c[sel]) >= 3.0:
                A = np.stack([np.ones(sel.sum()), e_c[sel]], 1)
                coef = np.linalg.lstsq(A, res[sel], rcond=None)[0]
                sel = near & (np.abs(res - coef[0] - coef[1] * e_c) < tol)
            else:
                coef = None
                break
        if coef is not None:
            k0 = (1 - c.ground_smooth) * k0 + c.ground_smooth * float(np.clip(coef[1], -0.12, 0.12))
            c0 = (1 - c.ground_smooth) * c0 + c.ground_smooth * float(np.clip(coef[0], -0.3, 0.3))
            self.surface = (k0, c0)
        surface = path.z[j] + c0 + k0 * e
        ground = np.clip(low[flat], surface - c.ground_tol, surface + c.ground_tol)
        h = w[:, 2] - ground
        ok = (h > c.h_min) & (h < c.h_max)
        s, e, h, self.hits = s[ok], e[ok], h[ok], w[ok]
        if len(s) < c.min_pts:
            return []
        gi = ((s - s.min()) / c.cell).astype(int)
        ge = ((e - e.min()) / c.cell).astype(int)
        grid = np.zeros((gi.max() + 1, ge.max() + 1), bool)
        grid[gi, ge] = True
        lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
        pl = lab[gi, ge]
        idx = np.arange(1, n + 1)
        cnt = np.bincount(pl, minlength=n + 1)[1:]
        s_lo, s_hi = ndimage.minimum(s, pl, idx), ndimage.maximum(s, pl, idx)
        e_lo, e_hi = ndimage.minimum(e, pl, idx), ndimage.maximum(e, pl, idx)
        top = ndimage.maximum(h, pl, idx)
        dets = []
        for k in np.nonzero(cnt >= c.min_pts)[0]:
            d = self._box(s_lo[k], s_hi[k], e_lo[k], e_hi[k])
            d["z"] = (d["z"], float(top[k]))
            dets.append(d)
        return dets

    def _box(self, s_lo, s_hi, e_lo, e_hi):
        """Road-aligned box from its extent in the road frame (s along the route, e lateral)."""
        path = self.path
        sc, ec = 0.5 * (s_lo + s_hi), 0.5 * (e_lo + e_hi)
        i = int(np.clip(np.searchsorted(path.s, sc), 0, len(path) - 1))
        yw = path.yaw[i]
        ds = sc - path.s[i]
        xy = path.xy[i] + ds * np.array([math.cos(yw), math.sin(yw)]) + ec * np.array([-math.sin(yw), math.cos(yw)])
        return dict(xy=xy, yaw=float(yw), s=(float(s_lo), float(s_hi)), e=(float(e_lo), float(e_hi)),
                    ext=np.array([max(0.5 * (s_hi - s_lo), 0.2), max(0.5 * (e_hi - e_lo), 0.2)]),
                    z=float(path.z[i]))

    # ---------- tracking ----------
    def update(self, frame, ego_idx):
        """Process the measurement of `frame` and return the confirmed tracks."""
        c = self.cfg
        ms = [(m, mount) for m, mount in ((self._latest(q, frame), mount)
                                         for q, mount in zip(self.queues, self.mounts)) if m is not None]
        if not ms:
            return [t for t in self.tracks if t["hits"] >= 2]
        stamp = max(m.timestamp for m, _ in ms)
        dt = stamp - self.stamp if self.stamp is not None else 0.0
        self.stamp = stamp
        dets = self._detect(ms, ego_idx)
        for t in self.tracks:  # constant-velocity prediction
            t["xy"] = t["xy"] + t["v"] * dt
            along = float(t["v"] @ np.array([math.cos(t["yaw"]), math.sin(t["yaw"])])) * dt
            t["s"] = (t["s"][0] + along, t["s"][1] + along)
        # greedy nearest-neighbour association
        pairs = sorted((float(np.hypot(*(d["xy"] - t["xy"]))), a, b)
                       for a, t in enumerate(self.tracks) for b, d in enumerate(dets))
        used_t, used_d = set(), set()
        for dist, a, b in pairs:
            if dist > c.gate or a in used_t or b in used_d:
                continue
            used_t.add(a)
            used_d.add(b)
            t, d = self.tracks[a], dets[b]
            r = d["xy"] - t["xy"]
            t["xy"] = t["xy"] + c.alpha * r
            if dt > 0:
                t["v_est"] = t["v_est"] + c.beta / dt * r
            t.update(z=d["z"], hits=t["hits"] + 1, miss=0)
            hist = t["hist"]
            hist.append((stamp, d["xy"]))
            while len(hist) > 2 and stamp - hist[1][0] >= c.static_win:
                hist.pop(0)
            span = stamp - hist[0][0]
            static = t["static"]  # new objects are static until their motion is observed
            if span >= 0.3:
                static = float(np.hypot(*(d["xy"] - hist[0][1]))) / span < c.v_static
            t["v"] = np.zeros(2) if static else t["v_est"]
            if static and t["static"]:  # grow the box with what is seen now
                box = self._box(min(t["s"][0], d["s"][0]), max(t["s"][1], d["s"][1]),
                                min(t["e"][0], d["e"][0]), max(t["e"][1], d["e"][1]))
                t.update(xy=box["xy"], yaw=box["yaw"], s=box["s"], e=box["e"], ext=box["ext"])
            else:
                t.update(yaw=d["yaw"], s=d["s"], e=d["e"], ext=d["ext"])
            t["static"] = static
        for a, t in enumerate(self.tracks):
            if a not in used_t:
                t["miss"] += 1
        self.tracks = [t for t in self.tracks
                       if t["miss"] <= (c.max_miss_static if t.get("static") else c.max_miss)]
        for b, d in enumerate(dets):
            if b not in used_d:  # new object: assumed static until its motion is observed
                self.tracks.append(dict(d, id=self.next_id, v=np.zeros(2), v_est=np.zeros(2), static=True,
                                        hist=[(stamp, d["xy"])], hits=1, miss=0))
                self.next_id += 1
        return [t for t in self.tracks if t["hits"] >= 2]
