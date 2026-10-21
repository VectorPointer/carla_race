"""Autonomous driver: path tracking, speed profile and collision avoidance.

- Lateral: pure pursuit with speed-dependent look-ahead (lecture 6).
- Longitudinal: full throttle up to the profile; braking with feedforward from the profile slope
  (dv/dt = v dv/ds) plus a proportional correction. Target = min(profile, safe speed).
- Physics: braking, acceleration, top speed and max steering come from VehiclePhysicsControl
  (physics.py); lateral grip is adapted online by raising a_lat until the car slides ~beta_max,
  and the real braking is measured (net of the slope) and corrected. The speed profile is
  recomputed when the estimates change.
- Perception: obstacles come only from a roof LiDAR (perception.py): detection on the point
  cloud and tracking; the other actors are never queried from the simulator.
- Avoidance: lateral offsets of the path are evaluated; obstacle positions are predicted
  (constant velocity, estimated by the tracker) and the conflict-free offset with the lowest cost is chosen.
  The safe speed guarantees stopping before the first conflict (ACC-like).
- Recovery: if the car wants to move but does not (wedged, spun, blocked by a stopped car), it
  reverses a few metres steering so the nose turns towards the free side, and drives on.
"""
import json
import math
from dataclasses import asdict, dataclass, fields

import carla
import numpy as np

try:
    import casadi as ca
except ImportError:
    ca = None

from carla_race.perception import Lidar
from carla_race.physics import VehicleLimits


@dataclass
class Params:
    # speed profile (planning)
    v_top: float = math.inf     # m/s, optional cap for tests; by default the physical top speed rules
    a_lat: float = 9.0          # m/s^2, initial lateral acceleration; adapted online
    # lateral grip adaptation: a_lat is raised until the car slides at beta_max
    beta_max: float = 0.10      # rad, allowed sideslip angle (~6 deg: controlled drift)
    adapt_up: float = 0.3       # 1/s, relative increase of a_lat when cornering without sliding
    adapt_dn: float = 0.3       # 1/s, relative decrease when sliding too much or leaving the line
    a_lat_min: float = 5.5      # don't let the estimated grip collapse and lose corner speed
    a_lat_max: float = 25.0
    # Where the road leaves room on the outside of a corner, push harder: the profile uses up to
    # slide_bonus more lateral acceleration than the estimated grip, since running a bit wide or
    # sliding there costs nothing.
    slide_bonus: float = 0.5    # fraction of extra lateral acceleration with full room
    slide_room: float = 4.0     # m of room on the outside for the full bonus
    # longitudinal (max braking: from the physics model, corrected by online measurement)
    brk_frac: float = 1.0       # fraction of max braking used in the profile (at the limit)
    # The engine model underestimates braking (Tesla: 4.1 m/s^2 vs ~8.5 measured), which made the car
    # brake far too early until the online estimate caught up: start from a tyre-limited prior.
    brk_prior: float = 7.5      # m/s^2, initial braking when the model says less
    safe_frac: float = 1.0      # fraction of max braking assumed for obstacles (speed > safety)
    preview: float = 0.3        # s, pedal preview to compensate actuator lag
    kp_thr: float = 0.6         # 1/(m/s), throttle gain
    kp_brk: float = 0.3         # 1/(m/s), brake correction gain
    ff_band: float = 1.5        # m/s, the profile's braking feedforward only acts this close to it
    # lateral
    la0: float = 3.0            # m, minimum pure pursuit look-ahead
    la_k: float = 0.30          # s, extra look-ahead per m/s
    la_max: float = 28.0        # m
    k_slip: float = 1.0         # counter-steer gain on the sideslip angle
    steer_rate: float = 3.0     # 1/s, max steering rate (normalized)
    steer_rate_hi: float = 1.2  # 1/s, same at high speed
    pedal_rate: float = 5.0     # 1/s, max rate at which the pedals are released
    brake_rate: float = 3.5     # 1/s, max rate at which the brake is applied
    ff_dead: float = 0.8        # m/s^2, profile slopes below this are handled by coasting
    # avoidance
    d_min: float = 1.5          # m, minimum gap when stopping behind an obstacle
    zone_before: float = 100.0  # m before an obstacle from which the profile has no slide bonus
    zone_after: float = 10.0    # m after it
    zone_brake: float = 0.6     # fraction of max braking to slow down for that zone
    d_block: float = 6.0        # m, gap kept to a stopped obstacle with no way around it: room for
                                # this car and the others to manoeuvre and get unblocked
    margin: float = 0.5         # m, extra lateral clearance to obstacles
    swerve_cost: float = 2.0    # cost of a swerve at the grip limit (prefers gentle ones when free)
    track_tau: float = 1.5      # s, time the controller takes to remove a tracking error
    k_int: float = 0.01         # rad/(m s), pure pursuit: integral of the lateral error (tyre slip
                                # makes it settle wide of the line in long corners)
    int_max: float = 0.05       # rad, limit of that correction
    switch_cost: float = 0.5    # extra cost of abandoning the manoeuvre in progress (with obstacles)
    reverse_cost: float = 5.0   # extra cost of turning back the other way mid-manoeuvre (indecision)
    obs_hold: float = 1.0       # s after the obstacles vanish during which the manoeuvre is kept
    clear_want: float = 1.5     # m of clearance to obstacles beyond `margin` worth going wider for
                                # (small things beside an obstacle, like a cone, are seen late)
    clear_cost: float = 1.5     # cost per m of that clearance missing (> the 0.4/m of the offset)
    offsets: tuple = (0.0, -0.8, 0.8, -1.6, 1.6, -2.4, 2.4, -3.2, 3.2, -4.4, 4.4, -6.0, 6.0)
    # recovery when stuck (wedged against a barrier, spun against a wall, nose-to-tail)
    stuck_v: float = 0.8        # m/s, below this the car is not moving
    stuck_time: float = 1.5     # s not moving while it wants to go before reversing
    stuck_time_blocked: float = 3.0  # s, same when it is waiting behind an obstacle (it may move)
    rev_dist: float = 4.0       # m, max reverse distance (no rear sensor: short and slow)
    rev_time: float = 3.0       # s, max reverse time
    rev_throttle: float = 0.5

    def save(self, fname):
        with open(fname, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, fname):
        with open(fname) as f:
            d = json.load(f)
        names = {x.name for x in fields(cls)}
        p = cls(**{k: v for k, v in d.items() if k in names})
        p.offsets = tuple(p.offsets)
        return p


class Driver:
    def __init__(self, world, vehicle, path, params=None, dt=0.05):
        self.world, self.map, self.car, self.path = world, world.get_map(), vehicle, path
        self.lidar = Lidar(world, vehicle, path, dt)
        self.p = params or Params()
        self.lim = VehicleLimits(vehicle)
        self.max_steer = self.lim.max_steer
        w = vehicle.get_physics_control().wheels
        front = np.mean([[x.position.x, x.position.y] for x in w[:2]], axis=0) / 100.0
        rear = np.mean([[x.position.x, x.position.y] for x in w[2:]], axis=0) / 100.0
        self.L = float(np.hypot(*(front - rear)))
        tr = vehicle.get_transform()
        fwd = np.array([math.cos(math.radians(tr.rotation.yaw)), math.sin(math.radians(tr.rotation.yaw))])
        # distance from the actor origin back to the rear axle (kinematic sideslip in turns)
        self.lr = float(np.clip((np.array([tr.location.x, tr.location.y]) - rear) @ fwd, 0.0, self.L))
        bb = vehicle.bounding_box
        self.half_w, self.half_l = bb.extent.y, bb.extent.x
        # start: the car may not be on the line (e.g. grid slot in another lane)
        self.idx = path.nearest(tr.location.x, tr.location.y, 0, window=300)
        yaw = path.yaw[self.idx]
        e = (-math.sin(yaw) * (tr.location.x - path.xy[self.idx, 0])
             + math.cos(yaw) * (tr.location.y - path.xy[self.idx, 1]))
        self.offset = self.target = float(np.clip(e, path.rel_lo[self.idx], path.rel_hi[self.idx]))
        self._hold_offset()
        self.integral = 0.0
        self.steer = self.throttle = self.brake = 0.0
        self.dbg = {}
        self.plan_ii, self.plan_pts = np.arange(0), np.zeros((0, 2))
        self.seen, self.sense_radius, self.threats, self.avoided = [], 0.0, set(), set()
        self.pose = (tr.location.x, tr.location.y, tr.location.z, math.radians(tr.rotation.yaw))
        self.a_lat, self.brake_decel = self.p.a_lat, max(self.lim.brake_decel, self.p.brk_prior)
        # real full-throttle acceleration / the engine model's (the model ignores losses: ~0.5-0.7)
        self.accel_scale = 1.0
        self.t = self.t_replan = 0.0
        self.stuck_t = self.free_t = 0.0
        # longitudinal hooks for controllers that also command acceleration (MPCDriver): the safe
        # speed cap from obstacles, and the desired acceleration (None = default pedal control)
        self.v_cap, self.accel_cmd = math.inf, None
        self.obs_zone = []
        self.t_obs = -math.inf  # last time obstacles were perceived
        self.track_err = 0.0  # actual lateral position - planned offset
        self.lat_int = 0.0    # integral of track_err (pure pursuit)
        self.rev, self.rev_tries = None, 0  # active reverse manoeuvre, consecutive attempts
        self._replan()

    def _accel(self, v):
        """Full-throttle acceleration at speed v: engine model corrected by the measured ratio."""
        return self.accel_scale * self.lim.accel(v)

    def _room_out(self, i, e=0.0):
        """Room (m) between lateral position `e` and the road band on the outside of the curve at
        index/indices `i`: kappa > 0 turns right (positive offsets), so its outside is the left."""
        path = self.path
        return np.where(path.kappa[i] > 0, e - path.rel_lo[i], path.rel_hi[i] - e)

    def _slide_frac(self, room):
        return np.clip(room / self.p.slide_room, 0.0, 1.0)

    def _replan(self):
        """Speed profile for this car from its physical limits and the estimated grip, which it
        uses harder in corners with room on the outside."""
        p, lim = self.p, self.lim
        idx = np.arange(len(self.path))
        a_lat = self.a_lat * (1.0 + p.slide_bonus * self._slide_frac(self._room_out(idx)))
        v_top, brk = min(p.v_top, lim.v_top), p.brk_frac * self.brake_decel
        self.v_ref = self.path.profile(v_top, a_lat, self._accel, brk)
        # without the bonus: near obstacles the car must follow its manoeuvre, not slide wide
        self.v_ref_tight = self.path.profile(v_top, self.a_lat, self._accel, brk)
        self.plan_lat, self.plan_brk, self.plan_acc = self.a_lat, self.brake_decel, self.accel_scale
        self.t_replan = self.t
        self.n_replan = getattr(self, "n_replan", -1) + 1

    # ---------- perception ----------
    def _obstacles(self, frame, radius):
        """Obstacles perceived by the LiDAR as (centre, yaw, extent, velocity, ahead).

        Order along the route comes from the road frame of the detections: measuring progress on
        the route makes it antisymmetric between two cars, so they cannot both yield and deadlock.
        Anything fully behind is ignored (avoiding a rear-end is the follower's job). Obstacles
        alongside are kept only for path choice (do not steer into them) and never make us brake.
        """
        s_ego = self.path.s[self.idx]
        obs, seen, zone = [], [], []
        for t in self.lidar.update(frame, self.idx):
            s_lo, s_hi = t["s"]
            if s_hi < s_ego - self.half_l or s_lo > s_ego + radius:
                continue
            ahead = 0.5 * (s_lo + s_hi) > s_ego + 0.3  # centre ahead: react before contact
            obs.append((t["xy"], t["yaw"], t["ext"], t["v"], ahead))
            if ahead:
                zone.append((s_lo, s_hi))
            z0, top = t["z"]
            seen.append(dict(id=t["id"], c=(t["xy"][0], t["xy"][1], z0 + 0.5 * top), yaw=t["yaw"],
                             ext=(t["ext"][0], t["ext"][1], 0.5 * top), v=tuple(t["v"]), ahead=ahead))
        self.seen, self.sense_radius = seen, min(radius, self.lidar.cfg.range)  # for visualization
        self.obs_zone = zone
        return obs

    # ---------- evaluation of a candidate offset ----------
    def _hold_offset(self):
        """No manoeuvre in progress: keep the current offset."""
        self.man = dict(s0=self.path.s[self.idx], o0=self.offset, m0=0.0, target=self.offset, length=1.0)
        self.off_slope = 0.0

    def _swerve_lengths(self, ii, off_tar, v):
        """Lengths of the lateral manoeuvre towards `off_tar`: the gentle default and, when it is
        shorter, the quickest one the remaining grip allows (and one in between).

        A smoothstep shift of D metres over L metres at speed v needs a peak lateral acceleration of
        6 D v^2 / L^2, on top of the v^2 |kappa| that the path itself is already using."""
        gentle = 5.0 + 2.0 * v  # short at low speed, to escape when blocked
        shift = abs(off_tar - self.offset)
        if shift < 0.1:
            return [gentle]
        k = np.abs(self.path.kappa[ii[:max(2, int(gentle / self.path.ds))]]).max()
        a_free = max(self.a_lat - v * v * k, 0.25 * self.a_lat)
        quick = max(5.0, v * math.sqrt(6.0 * shift / a_free))
        if quick > 0.8 * gentle:
            return [gentle]
        return [gentle, math.sqrt(quick * gentle), quick]

    def _candidate(self, ii, off_tar, v, obs, length, man=None):
        """Cost of a lateral manoeuvre: a cubic Hermite curve from offset o0 with lateral slope m0
        (d offset / ds) at s0 to `off_tar`, flat, `length` m later. By default it starts here and
        now from the current lateral state, so changing target or replanning never throws away the
        lateral speed already gained (a manoeuvre restarted from zero slope every step never got
        the car across); `man` continues the one in progress."""
        p = self.p
        path = self.path
        d = (ii - ii[0]) * path.ds
        if man:
            s0, o0, m0 = man["s0"], man["o0"], man["m0"]
        else:
            s0, o0, m0 = path.s[ii[0]], self.offset, self.off_slope
        x = np.clip((path.s[ii] - s0) / length, 0, 1)
        off = (o0 * (2 * x ** 3 - 3 * x ** 2 + 1) + m0 * length * (x ** 3 - 2 * x ** 2 + x)
               + off_tar * (3 * x ** 2 - 2 * x ** 3))
        # stay on the road: clipping a ramp against a closing bound leaves a corner, so the clip
        # correction is rounded (~9 m window) and clipped again (the bounds change slowly, the
        # second clip only touches the apex); where nothing is clipped the curve stays exact, so
        # its initial lateral slope is kept
        corr = np.clip(off, path.rel_lo[ii], path.rel_hi[ii]) - off
        if corr.any():
            w = 4
            corr = np.convolve(np.pad(corr, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), mode="valid")
        off = np.clip(off + corr, path.rel_lo[ii], path.rel_hi[ii])
        pts = np.stack([path.xy[ii, 0] - np.sin(path.yaw[ii]) * off,
                        path.xy[ii, 1] + np.cos(path.yaw[ii]) * off], axis=1)
        v_pred = np.maximum(0.5 * (v + self.v_ref[ii]), 2.0)
        t = np.concatenate([[0.0], np.cumsum(path.ds / v_pred[:-1])])
        # where the car will really be: the plan plus the current tracking error (the car may be
        # metres wide of it after a fast corner), which the controller takes ~track_tau s to remove
        off_car = off + self.track_err * (0.5 + 0.5 * np.exp(-t / p.track_tau))  # half may persist
        pts_car = np.stack([path.xy[ii, 0] - np.sin(path.yaw[ii]) * off_car,
                            path.xy[ii, 1] + np.cos(path.yaw[ii]) * off_car], axis=1)
        yaw = path.yaw[ii]
        r_ego = self.half_w + p.margin
        cost, gap, v_lead, side, hits, clear = 0.0, np.inf, 0.0, False, set(), np.inf
        # circles along the front half of the car (rear contacts are the follower's problem)
        for sh in (0.0, 0.5 * self.half_l, self.half_l):
            cp = pts_car + sh * np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
            for k, (c, oy, ext, ov, ahead) in enumerate(obs):
                pc = c[None, :] + t[:, None] * ov[None, :]
                lx = (cp - pc)
                co, si = math.cos(oy), math.sin(oy)
                ax = np.maximum(np.abs(lx[:, 0] * co + lx[:, 1] * si) - ext[0], 0)
                ay = np.maximum(np.abs(-lx[:, 0] * si + lx[:, 1] * co) - ext[1], 0)
                dist = np.hypot(ax, ay)
                if ahead:
                    clear = min(clear, float(dist.min()) - r_ego)
                bad = np.nonzero(dist < r_ego)[0]
                if bad.size:
                    hits.add(k)
                if bad.size and not ahead:
                    side = True
                elif bad.size and d[bad[0]] < gap:
                    gap = d[bad[0]] - sh - self.half_l
                    tan = np.array([math.cos(yaw[bad[0]]), math.sin(yaw[bad[0]])])
                    v_lead = max(0.0, float(ov @ tan))
        # Return to the racing line when free: the pull to the line must outweigh the hysteresis on the
        # current target, otherwise any offset taken once (avoidance, grid slot) is kept for ever.
        cost += 0.4 * abs(off_tar) + 0.1 * abs(off_tar - self.target)
        # quick swerves use up grip: only worth it when the gentle ones are blocked (only the lateral
        # acceleration beyond that of the gentle manoeuvre counts, or the car would never come back)
        gentle = 5.0 + 2.0 * v
        a_extra = 6.0 * abs(off_tar - o0) * v * v * max(1.0 / length ** 2 - 1.0 / gentle ** 2, 0.0)
        cost += p.swerve_cost * a_extra / self.a_lat
        # perception grows obstacles as more of them is seen: pass with room to spare when there is
        cost += p.clear_cost * min(max(p.clear_want - clear, 0.0), p.clear_want)
        if side:  # would steer into a car alongside
            cost += 80.0
        if np.isfinite(gap):  # blocked ahead: prefer any free offset (overtake), else the longest gap
            cost += 60.0 + max(0.0, 100.0 - gap)
        return cost, pts, gap, v_lead, hits, off

    def _choose(self, ii, v, obs):
        """Best lateral manoeuvre: the one in progress, continued; new gentle ones towards the other
        offsets; quicker ones only if every gentle one is blocked (the car would have to brake).
        Returns ((manoeuvre, candidate result), hits of the racing line)."""
        p, path, man = self.p, self.path, self.man
        best = (man, self._candidate(ii, man["target"], v, obs, man["length"], man))
        line_hits = best[1][4] if man["target"] == 0.0 else set()
        if not obs and self.t - self.t_obs < p.obs_hold:
            return best, line_hits  # obstacles just vanished (lost track?): carry on with the plan
        # direction of the manoeuvre in progress, while it is still under way
        moving = abs(man["target"] - man["o0"]) > 0.5 and abs(self.offset - man["target"]) > 0.3
        heading = math.copysign(1.0, man["target"] - man["o0"]) if moving else 0.0
        for quick in (False, True):
            if quick and not np.isfinite(best[1][2]):
                break
            for o in p.offsets:
                if o == man["target"] and not quick:
                    continue  # already evaluated as the continuation
                lengths = self._swerve_lengths(ii, o, v)
                for length in (lengths[1:] if quick else lengths[:1]):
                    res = self._candidate(ii, o, v, obs, length)
                    if o == 0.0 and not quick and man["target"] != 0.0:
                        line_hits = res[4]
                    # switching manoeuvre must pay off clearly, or noisy perception makes it flicker
                    # between options and none of them ever gets the car across; turning back the
                    # other way (left <-> right) only when the current side is really blocked
                    extra = 0.0
                    if obs:
                        extra = p.switch_cost
                        if heading and (o - self.offset) * heading < 0:
                            extra += p.reverse_cost
                    if res[0] + extra < best[1][0]:
                        best = (dict(s0=path.s[self.idx], o0=self.offset, m0=self.off_slope, target=o,
                                     length=length), res)
        return best, line_hits

    # ---------- adaptation to the physics engine ----------
    def _adapt(self, v, beta, wide, room, fwd3, dt):
        """Grip and braking estimates. Only real sliding lowers the grip: running wide on the outside
        of the curve and sideslip beyond the kinematic one (the actor origin is ahead of the rear
        axle, so in a turn its velocity points inwards even without any tyre slip). The corner cut
        of pure pursuit on the inside is a geometric error, not lost grip. With `room` (m) left on the
        outside, more sideslip is tolerated before calling it lost grip."""
        p = self.p
        kap_s = self.path.kappa[self.idx]
        kap = abs(kap_s)
        beta = beta - math.atan(self.lr * kap_s)
        # the estimate stays strict: a car that is allowed to slide more before it counts never
        # learns the real grip and keeps sliding (and stops following the plan). Using the room on
        # the outside is the profile's job (slide_bonus).
        beta_lim = p.beta_max
        if kap > 0.008 and v > 8.0:  # cornering: search for the grip limit
            if abs(beta) > beta_lim or wide > 0.3:
                self.a_lat *= 1.0 - p.adapt_dn * dt
            elif abs(beta) < 0.5 * p.beta_max and wide < 0.05 and v > 0.93 * math.sqrt(self.a_lat / kap):
                self.a_lat *= 1.0 + p.adapt_up * dt
            self.a_lat = float(np.clip(self.a_lat, p.a_lat_min, p.a_lat_max))
        if self.brake > 0.8 and self.throttle == 0.0 and v > 5.0:  # measured real braking
            acc = self.car.get_acceleration()
            # remove gravity along the slope (downhill it hides braking, uphill it adds to it)
            a_meas = (-(acc.x * fwd3.x + acc.y * fwd3.y + acc.z * fwd3.z) - 9.81 * fwd3.z) / self.brake
            # (an upper bound so that impacts are not taken for braking)
            if 0.5 * self.lim.brake_decel < a_meas < 1.5 * max(self.lim.brake_decel, self.p.brk_prior):
                self.brake_decel = 0.95 * self.brake_decel + 0.05 * a_meas
        a_model = float(self.lim.accel(v))
        if self.throttle > 0.99 and self.brake == 0.0 and v > 5.0 and a_model > 1.0 and abs(kap_s) < 0.01:
            acc = self.car.get_acceleration()  # measured real acceleration, net of the slope
            a_meas = (acc.x * fwd3.x + acc.y * fwd3.y + acc.z * fwd3.z) + 9.81 * fwd3.z
            if 0.2 < a_meas / a_model < 1.5:
                self.accel_scale = 0.98 * self.accel_scale + 0.02 * a_meas / a_model
        changed = (abs(self.a_lat / self.plan_lat - 1) > 0.03
                   or abs(self.brake_decel / self.plan_brk - 1) > 0.05
                   or abs(self.accel_scale / self.plan_acc - 1) > 0.05)
        if changed and self.t - self.t_replan > 1.0:
            self._replan()

    # ---------- recovery when stuck ----------
    def _recover(self, x, y, v, v_t, gap, alpha, e, dt, done):
        """Reverse manoeuvre when the car wants to move but does not; None = normal driving.

        While reversing, the steering turns the nose the opposite way, so steering away from the
        target makes the car face it when it drives forward again. There is no rear sensor: the
        manoeuvre is short, slow, and ends as soon as the car stops moving backwards."""
        p = self.p
        if v > 3.0:
            self.free_t += dt
            if self.free_t > 2.0:
                self.rev_tries = 0
        else:
            self.free_t = 0.0
        if self.rev is None:
            blocked = np.isfinite(gap) and gap < p.d_min + 1.0
            wants = v_t > 1.5 or blocked
            self.stuck_t = self.stuck_t + dt if (v < p.stuck_v and wants and not done) else 0.0
            if self.stuck_t < (p.stuck_time_blocked if blocked else p.stuck_time):
                return None
            # nose must turn towards the target point; if it is straight ahead (blocked by something
            # in front), towards the side of the chosen offset; alternate when a try did not help
            turn = alpha if abs(alpha) > 0.15 else (self.target - e)
            side = 1.0 if turn >= 0 else -1.0
            if self.rev_tries % 2 == 1:
                side = -side
            self.rev_tries += 1
            self.rev = dict(t0=self.t, xy=(x, y), steer=-side)
            self.integral, self.stuck_t, self.lat_int = 0.0, 0.0, 0.0
        r = self.rev
        el = self.t - r["t0"]
        moved = math.hypot(x - r["xy"][0], y - r["xy"][1])
        if moved > p.rev_dist or el > p.rev_time or (el > 1.0 and v < 0.3):
            self.rev = None
            self.steer, self.throttle, self.brake = -r["steer"], 0.0, 0.0  # leave with the opposite lock
            return None
        self.steer, self.throttle, self.brake = r["steer"], p.rev_throttle, 0.0
        return carla.VehicleControl(throttle=p.rev_throttle, steer=r["steer"], reverse=True)

    # ---------- manual driving ----------
    def perceive(self, frame):
        """Localization and sensors only, while a human drives: keeps the tracks and the view alive."""
        tr, vel = self.car.get_transform(), self.car.get_velocity()
        x, y = tr.location.x, tr.location.y
        self.pose = (x, y, tr.location.z, math.radians(tr.rotation.yaw))
        self.idx = self.path.nearest(x, y, max(self.idx - 290, 0), window=600)  # it may drive anywhere
        self._obstacles(frame, 150.0)
        self.threats, self.avoided = set(), set()
        self.plan_ii, self.plan_pts = np.arange(0), np.zeros((0, 2))
        self.dbg = dict(v=math.hypot(vel.x, vel.y), v_t=0.0, gap=np.inf, v_lead=0.0, off=self.offset,
                        target=self.target, idx=self.idx, out=0.0, beta=0.0, a_lat=self.a_lat,
                        brk=self.brake_decel, mode="manual")
        return self.idx >= len(self.path) - 3

    def resume(self, ctl):
        """Take over again from the manual control `ctl`, starting from where the car is now."""
        x, y, _, _ = self.pose
        i = self.idx
        e = -math.sin(self.path.yaw[i]) * (x - self.path.xy[i, 0]) + math.cos(self.path.yaw[i]) * (y - self.path.xy[i, 1])
        self.offset = self.target = float(np.clip(e, self.path.rel_lo[i], self.path.rel_hi[i]))
        self._hold_offset()
        self.steer, self.throttle, self.brake = ctl.steer, ctl.throttle, ctl.brake
        self.integral, self.stuck_t, self.rev, self.rev_tries = 0.0, 0.0, None, 0
        self.lat_int = 0.0

    def _plan_frame(self, x, y, yaw, pts):
        """Lateral and heading errors and curvature w.r.t. the planned local trajectory `pts`
        (racing line plus the avoidance manoeuvre), not the racing line: a controller that holds the
        car parallel to the racing line fights every swerve and reaches the obstacle late.

        Returns e_y (m, positive = right of the plan), e_psi (rad), the arc length of each plan
        point relative to the car, the plan curvature there and the curvature at the car."""
        d = np.diff(pts, axis=0)
        seg = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
        hdg = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        s = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
        m = min(len(hdg), 20)
        j = int(np.argmin(np.hypot(pts[:m, 0] - x, pts[:m, 1] - y)))
        ref_yaw = hdg[j]
        e_y = -math.sin(ref_yaw) * (x - pts[j, 0]) + math.cos(ref_yaw) * (y - pts[j, 1])
        e_psi = (yaw - ref_yaw + math.pi) % (2 * math.pi) - math.pi
        kap = np.gradient(hdg, s) if len(hdg) > 2 else np.zeros(len(hdg))
        w = 2  # ~5 m moving average: the plan is sampled every metre
        kap = np.convolve(np.pad(kap, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), mode="valid")
        return e_y, e_psi, s - s[j], kap, float(kap[j])

    def _lateral_delta(self, x, y, yaw, vel, v, pts):
        """Return steering angle and sideslip for the selected local trajectory."""
        p = self.p
        l = float(np.clip(p.la0 + p.la_k * v, p.la0, p.la_max))
        rel = pts - np.array([x, y])
        dist = np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(dist >= l)) if np.any(dist >= l) else len(pts) - 1
        alpha = math.atan2(rel[k, 1], rel[k, 0]) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        delta = math.atan2(2 * self.L * math.sin(alpha), max(dist[k], 1e-3))
        # positive error = right of the plan = steer left (negative); only while driving forward on
        # a settled offset: during a manoeuvre the lag behind the plan is not a bias, and
        # integrating it made the car overshoot the manoeuvre (it leaks away instead)
        settled = abs(self.offset - self.man["target"]) < 0.2
        if v > 3.0 and settled:
            self.lat_int = float(np.clip(self.lat_int + self.track_err * self.dt_step,
                                         -p.int_max / p.k_int, p.int_max / p.k_int))
        else:
            self.lat_int *= 1.0 - min(self.dt_step / 0.5, 1.0)
        delta -= p.k_int * self.lat_int
        # SLIP beta correction. Velocities faster than 4 m/s are slippery during cornering.
        beta = 0.0
        if v > 4.0:
            beta = (math.atan2(vel.y, vel.x) - yaw + math.pi) % (2 * math.pi) - math.pi
            beta = float(np.clip(beta, -0.8, 0.8))
            # counter-steer only a real slide: below beta_max the sideslip is the normal tyre slip of
            # a fast corner, and steering against it made every car run 1-2 m wide in long bends
            delta += p.k_slip * math.copysign(max(abs(beta) - p.beta_max, 0.0), beta)
        return delta, beta, alpha

    # ---------- control step ----------
    def destroy(self):
        self.lidar.destroy()

    def step(self, dt, frame=None):
        """One control step; `frame` (from world.tick()) synchronizes the sensor data."""
        p, path = self.p, self.path
        tr, vel = self.car.get_transform(), self.car.get_velocity()
        x, y, yaw = tr.location.x, tr.location.y, math.radians(tr.rotation.yaw)
        self.pose = (x, y, tr.location.z, yaw)
        v = math.hypot(vel.x, vel.y)
        self.t += dt
        self.dt_step = dt
        self.idx = path.nearest(x, y, self.idx)
        a_safe = p.safe_frac * self.brake_decel

        horizon = float(np.clip(4.0 * v + v * v / (2 * a_safe), 30.0, 150.0))
        n = int(horizon / path.ds)
        ii = np.arange(self.idx, min(self.idx + n, len(path)))
        if len(ii) < 3:
            return carla.VehicleControl(brake=1.0, hand_brake=True), True

        obs = self._obstacles(frame, horizon + 20.0)
        i = self.idx
        e_now = -math.sin(path.yaw[i]) * (x - path.xy[i, 0]) + math.cos(path.yaw[i]) * (y - path.xy[i, 1])
        self.track_err = e_now - self.offset
        if obs:
            self.t_obs = self.t
        best, line_hits = self._choose(ii, v, obs)
        self.man, (_, pts, gap, v_lead, hits, off) = best
        self.target = self.man["target"]
        # obstacles in conflict with the chosen trajectory / with the racing line (for visualization)
        self.threats = {self.seen[k]["id"] for k in hits}
        self.avoided = {self.seen[k]["id"] for k in line_hits} - self.threats
        self.plan_ii, self.plan_pts = ii, pts  # chosen local trajectory (for visualization)
        # follow the chosen manoeuvre: the offset where the car will be at the next step
        d_plan = (ii - ii[0]) * path.ds
        self.offset = float(np.interp(v * dt, d_plan, off))
        self.off_slope = float(np.interp(v * dt + path.ds, d_plan, off)) - self.offset
        self.off_slope /= path.ds

        # target speed: curvature profile vs. safe speed
        j = min(self.idx + int(v * 0.4 / path.ds) + 1, len(path) - 1)
        prof = self.v_ref
        v_t = float(prof[self.idx:j + 1].min())
        # around obstacles ahead, no slide bonus (a car sliding wide does not follow its
        # manoeuvre), reached with a gentle ramp from where they are seen: switching the whole
        # profile at once braked hard in mid-corner, which made the car run wide anyway
        s_now = path.s[self.idx]
        for s_lo, s_hi in self.obs_zone:
            a, b = np.searchsorted(path.s, [s_lo - p.zone_before, s_hi + p.zone_after])
            a = max(int(a), self.idx)
            if b > a:
                d = path.s[a:b] - s_now
                v_t = min(v_t, float(np.sqrt(self.v_ref_tight[a:b] ** 2
                                             + 2.0 * p.zone_brake * self.brake_decel * d).min()))
        if np.isfinite(gap):
            # the chosen trajectory is blocked only when every option is: if what blocks it is not
            # moving, wait well short of it instead of nosing in
            room = max(gap - (p.d_block if v_lead < 1.0 else p.d_min), 0.0)
            self.v_cap = math.sqrt(v_lead ** 2 + 2 * a_safe * room)
            v_t = min(v_t, self.v_cap)
        else:
            self.v_cap = math.inf
        self.accel_cmd = None

        delta, beta, alpha = self._lateral_delta(x, y, yaw, vel, v, pts)
        # the engine reduces max steering with speed (steering_curve)
        steer = float(np.clip(delta / (self.max_steer * self.lim.steer_factor(v)), -1, 1))

        e = (-math.sin(path.yaw[self.idx]) * (x - path.xy[self.idx, 0])
             + math.cos(path.yaw[self.idx]) * (y - path.xy[self.idx, 1]))
        out = max(e - path.rel_hi[self.idx], path.rel_lo[self.idx] - e, 0.0)  # m outside the safe band
        # outside of the curve: kappa > 0 turns right (positive offsets), so the outside is the left
        wide = max(path.rel_lo[self.idx] - e, 0.0) if path.kappa[self.idx] > 0 else max(e - path.rel_hi[self.idx], 0.0)
        self._adapt(v, beta, wide, float(self._room_out(self.idx, e)), tr.get_forward_vector(), dt)
        self.dbg = dict(v=v, v_t=v_t, gap=gap, v_lead=v_lead, off=self.offset, target=self.target,
                        idx=self.idx, out=out, beta=beta, a_lat=self.a_lat, brk=self.brake_decel,
                        mode="reverse" if self.rev else "race")
        ctl = self._recover(x, y, v, v_t, gap, alpha, e, dt, done=self.idx >= len(path) - 3)
        self.dbg["mode"] = "reverse" if self.rev else "race"
        if ctl is not None:
            return ctl, False

        # feedforward: deceleration required by the profile slightly ahead (actuator lag),
        # averaged over ~2 m so the discrete profile does not make the pedal chatter
        i0 = min(self.idx + int(v * p.preview / path.ds), len(path) - 2)
        i1 = min(i0 + max(1, int(round(2.0 / path.ds))), len(path) - 1)
        a_ff = v * (prof[i1] - prof[i0]) / ((i1 - i0) * path.ds)
        err = v_t - v
        # the slope of the profile only says how to brake while riding on it: well below it (after a
        # slow corner, a stop or the start) the car must accelerate, even inside a braking zone
        on_profile = err < p.ff_band
        throttle = brake = 0.0
        if err > -0.5 and (a_ff > -p.ff_dead or not on_profile):
            self.integral = float(np.clip(self.integral + max(err, 0) * dt, 0, 5))
            throttle = float(np.clip(p.kp_thr * err + 0.08 * self.integral, 0, 1))
        else:
            self.integral = 0.0
            brake = float(np.clip(-a_ff / self.brake_decel + p.kp_brk * max(-err, 0), 0, 1))
        if self.accel_cmd is not None:  # the controller commands the acceleration directly
            a = self.accel_cmd
            if a > 0.0:
                throttle, brake = float(np.clip(a / max(float(self._accel(v)), 1.0), 0.0, 1.0)), 0.0
            elif a < -p.ff_dead:  # milder deceleration: coast (drag and engine braking)
                throttle, brake = 0.0, float(np.clip(-a / self.brake_decel, 0.0, 1.0))
            else:
                throttle = brake = 0.0
        if np.isfinite(gap) and gap < p.d_min:
            throttle, brake = 0.0, 1.0
        done = self.idx >= len(path) - 3
        emergency = done or (np.isfinite(gap) and gap < p.d_min)
        # smoothing: rate limits on steering (lower at high speed) and pedals
        sr = p.steer_rate_hi + (p.steer_rate - p.steer_rate_hi) / (1.0 + (v / 12.0) ** 2)
        self.steer += float(np.clip(steer - self.steer, -sr * dt, sr * dt))
        pr = p.pedal_rate * dt
        if emergency:
            self.throttle, self.brake = 0.0, brake
        else:
            if brake > self.brake:  # apply smoothly, release at the pedal rate
                self.brake = min(brake, self.brake + p.brake_rate * dt)
            else:
                self.brake = max(brake, self.brake - pr)
            if self.brake > 0.05 or brake > 0.05:  # never throttle and brake together
                self.throttle = 0.0
            else:
                self.throttle += float(np.clip(throttle - self.throttle, -pr, pr))
        return carla.VehicleControl(throttle=self.throttle, steer=self.steer, brake=self.brake), done


class StateFeedbackDriver(Driver):
    """Shared race driver with state-feedback lateral steering."""
    k_y = 0.6
    k_psi = 2.3
    k_beta = 0.1
    k_r = 0.45
    k_ff = 1.0

    def _lateral_delta(self, x, y, yaw, vel, v, pts):
        v_scale = min(v / 40.0, 1.0)
        k_y = self.k_y * (1.0 - 0.5 * v_scale)
        k_psi = self.k_psi * (1.0 - 0.2 * v_scale)
        lookahead = float(np.clip(self.p.la0 + self.p.la_k * v, self.p.la0, self.p.la_max))
        rel = pts - np.array([x, y])
        distances = np.hypot(rel[:, 0], rel[:, 1])
        target_idx = int(np.argmax(distances >= lookahead)) if np.any(distances >= lookahead) else len(pts) - 1
        alpha = math.atan2(rel[target_idx, 1], rel[target_idx, 0]) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi

        e_y, e_psi, _, _, kap = self._plan_frame(x, y, yaw, pts)
        beta = 0.0
        if v > 4.0:
            beta = (math.atan2(vel.y, vel.x) - yaw + math.pi) % (2 * math.pi) - math.pi
            beta = float(np.clip(beta, -0.8, 0.8))

        yaw_rate = math.radians(self.car.get_angular_velocity().z)
        delta = (self.k_ff * math.atan(self.L * kap)
                 - k_y * e_y
                 - k_psi * e_psi
                 - self.k_beta * beta
                 - self.k_r * yaw_rate)
        return delta, beta, alpha

class NonlinearStateFeedbackDriver(Driver):
    """Shared race driver with non linear state-feedback lateral steering."""

    k_y = 0.6
    k_psi = 2.3
    k_beta = 0.1
    k_r = 0.45
    k_ff = 1.0

    def _lateral_delta(self, x, y, yaw, vel, v, pts):

        def sinc(x):
            """Normalized sinc function: sin(x)/x."""
            return 1.0 if abs(x) < 1e-6 else math.sin(x) / x

        v_scale = min(v / 40.0, 1.0)
        k_y = self.k_y * (1.0 - 0.5 * v_scale)
        k_psi = self.k_psi * (1.0 - 0.2 * v_scale)

        lookahead = float(np.clip(self.p.la0 + self.p.la_k * v, self.p.la0, self.p.la_max))
        rel = pts - np.array([x, y])
        distances = np.hypot(rel[:, 0], rel[:, 1])
        target_idx = int(np.argmax(distances >= lookahead)) if np.any(distances >= lookahead) else len(pts) - 1
        alpha = math.atan2(rel[target_idx, 1], rel[target_idx, 0]) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi

        e_y, e_psi, _, _, kap = self._plan_frame(x, y, yaw, pts)

        beta = 0.0
        if v > 4.0:
            beta = (math.atan2(vel.y, vel.x) - yaw + math.pi) % (2 * math.pi) - math.pi
            beta = float(np.clip(beta, -0.8, 0.8))

        yaw_rate = math.radians(self.car.get_angular_velocity().z)
        delta = (self.k_ff * math.atan(self.L * kap)
                 - k_y * sinc(e_psi) * e_y
                 - k_psi * e_psi
                 - self.k_beta * beta
                 - self.k_r * yaw_rate)
        return delta, beta, alpha


class MPCDriver(Driver):
    """Kinematic-error MPC for path following that commands steering and acceleration together.

    States (e_y, e_psi, v); inputs (delta, a) with v' = a (lecture 7: path + velocity control in
    one problem, the "combined approach"). The cost tracks the speed profile of the driver (capped by
    the safe speed to obstacles) and the path; the acceleration is bounded by what the engine and the
    brakes can do, and the lateral acceleration v^2 tan(delta)/L by the estimated grip (soft, with a
    slack). The acceleration is converted to pedals in Driver.step.
    """

    horizon = 15       # steps
    mpc_dt = 0.1       # s per step: 1.5 s of preview at a lower solve cost
    q_y = 0.1
    q_psi = 0.9
    r_delta = 0.4
    r_rate = 10.0
    q_v = 1.2          # speed tracking
    r_a = 0.002
    r_da = 0.01        # acceleration change (jerk)
    q_slack = 10.0      # penalty on exceeding the lateral acceleration limit

    def __init__(self, *args, **kwargs):
        if ca is None:
            raise RuntimeError("MPCDriver requires CasADi; install it in the CARLA Python environment")
        self.dt = kwargs.get("dt", 0.05)
        super().__init__(*args, **kwargs)
        self._build_mpc()

    def _build_mpc(self):
        n = self.horizon
        self._mpc_x0 = ca.SX.sym("x0", 2)
        self._mpc_v = ca.SX.sym("v")
        self._mpc_kappa = ca.SX.sym("kappa", n)
        self._mpc_prev = ca.SX.sym("prev_delta")
        # 1. Definimos los pesos como parámetros simbólicos
        self._mpc_weights = ca.SX.sym("weights", 4)  # [q_y, q_psi, r_delta, r_rate]
        q_y, q_psi, r_delta, r_rate = (
            self._mpc_weights[0],
            self._mpc_weights[1],
            self._mpc_weights[2],
            self._mpc_weights[3],
        )

        controls = ca.SX.sym("delta", n)
        state = self._mpc_x0
        cost = 0
        dt = self.mpc_dt

        for i in range(n):
            delta = controls[i]
            ey, epsi = state[0], state[1]
            cost += q_y * ey ** 2 + q_psi * epsi ** 2
            cost += r_delta * delta ** 2
            previous = self._mpc_prev if i == 0 else controls[i - 1]
            cost += r_rate * (delta - previous) ** 2
            state = ca.vertcat(
                ey + dt * self._mpc_v * ca.sin(epsi),
                epsi + dt * (self._mpc_v / self.L * ca.tan(delta) - self._mpc_kappa[i] * self._mpc_v),
            )

        cost += q_y * state[0] ** 2 + q_psi * state[1] ** 2

        # 2. Añadimos self._mpc_weights al vector de parámetros 'p'
        p_vector = ca.vertcat(
            self._mpc_x0,
            self._mpc_v,
            self._mpc_kappa,
            self._mpc_prev,
            self._mpc_weights
        )

        nlp = {"x": controls, "p": p_vector, "f": cost}

        self._mpc_solver = ca.nlpsol("mpc", "ipopt", nlp, {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.max_iter": 40,
            "ipopt.sb": "yes",
        })
        self._mpc_last = np.zeros(n)

    def _lateral_delta(self, x, y, yaw, vel, v, pts):
        path = self.path
        e_y, e_psi, s_plan, kap_plan, _ = self._plan_frame(x, y, yaw, pts)

        # curvature of the planned trajectory (with the avoidance manoeuvre) ahead of the car
        kappa = np.interp(np.arange(self.horizon) * max(v, 3.0) * self.mpc_dt, s_plan, kap_plan)

        delta_limit = self.max_steer * self.lim.steer_factor(v)
        previous = float(self._mpc_last[0])

        # Seleccionar pesos según el tramo / velocidad
        if v > 12.0:  # Tramo rápido (Autopista)
            weights = [0.8, 1.8, 0.15, 8.0]     # [q_y, q_psi, r_delta, r_rate]
        else:         # Tramo lento / Esquiva de obstáculos
            weights = [1.5, 2.5, 0.15, 8.0]

        # Concatenar todos los parámetros numéricos en el mismo orden que en _build_mpc
        p = np.concatenate(([e_y, e_psi, max(v, 0.1)], kappa, [previous], weights))

        try:
            result = self._mpc_solver(
                x0=self._mpc_last,
                p=p,
                lbx=-delta_limit,
                ubx=delta_limit,
            )
            sequence = np.asarray(result["x"]).reshape(-1)
            self._mpc_last = np.concatenate((sequence[1:], [sequence[-1]]))
            delta = float(sequence[0])
        except RuntimeError:
            delta = previous

        alpha = math.atan2(pts[min(len(pts) - 1, 1), 1] - y, pts[min(len(pts) - 1, 1), 0] - x) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        beta = 0.0
        if v > 4.0:
            beta = (math.atan2(vel.y, vel.x) - yaw + math.pi) % (2 * math.pi) - math.pi

        return delta, beta, alpha
