"""Autonomous driver: path tracking, speed profile and collision avoidance.

- Lateral: pure pursuit with speed-dependent look-ahead (lecture 6).
- Longitudinal: full throttle up to the profile; braking with feedforward from the profile slope
  (dv/dt = v dv/ds) plus a proportional correction. Target = min(profile, safe speed).
- Physics: braking, acceleration, top speed and max steering come from VehiclePhysicsControl
  (physics.py); lateral grip is adapted online by raising a_lat until the car slides ~beta_max,
  and the real braking is measured and corrected. The speed profile is recomputed when the
  estimates change.
- Avoidance: lateral offsets of the path are evaluated; obstacle positions are predicted
  (constant velocity) and the conflict-free offset with the lowest cost is chosen.
  The safe speed guarantees stopping before the first conflict (ACC-like).
"""
import json
import math
from dataclasses import asdict, dataclass, fields

import carla
import numpy as np

from carla_race.physics import VehicleLimits


@dataclass
class Params:
    # speed profile (planning)
    v_top: float = 90.0         # m/s, optional cap; normally the physical top speed rules
    a_lat: float = 9.0          # m/s^2, initial lateral acceleration; adapted online
    a_acc: float = 8.0          # m/s^2, generic ramp (only without physics model, see physics.py)
    a_brk: float = 5.0          # m/s^2, generic braking (same)
    # lateral grip adaptation: a_lat is raised until the car slides at beta_max
    beta_max: float = 0.10      # rad, allowed sideslip angle (~6 deg: controlled drift)
    adapt_up: float = 0.08      # 1/s, relative increase of a_lat when cornering without sliding
    adapt_dn: float = 0.6       # 1/s, relative decrease when sliding too much or leaving the line
    a_lat_min: float = 4.0
    a_lat_max: float = 25.0
    # longitudinal (max braking: from the physics model, corrected by online measurement)
    brk_frac: float = 0.95      # fraction of max braking used in the profile
    safe_frac: float = 1.0      # fraction of max braking assumed for obstacles (speed > safety)
    preview: float = 0.3        # s, pedal preview to compensate actuator lag
    kp_thr: float = 0.6         # 1/(m/s), throttle gain
    kp_brk: float = 0.3         # 1/(m/s), brake correction gain
    # lateral
    la0: float = 3.0            # m, minimum pure pursuit look-ahead
    la_k: float = 0.30          # s, extra look-ahead per m/s
    la_max: float = 28.0        # m
    k_slip: float = 1.0         # counter-steer gain on the sideslip angle
    steer_rate: float = 3.0     # 1/s, max steering rate (normalized)
    steer_rate_hi: float = 1.2  # 1/s, same at high speed
    pedal_rate: float = 5.0     # 1/s, max throttle/brake rate
    # avoidance
    d_min: float = 1.5          # m, minimum gap when stopping behind an obstacle
    margin: float = 0.35        # m, extra lateral clearance to obstacles
    lat_rate: float = 3.0       # m/s, max rate of change of the lateral offset
    offsets: tuple = (0.0, -0.8, 0.8, -1.6, 1.6, -2.4, 2.4, -3.2, 3.2, -4.4, 4.4, -6.0, 6.0)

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
    def __init__(self, world, vehicle, path, params=None):
        self.world, self.map, self.car, self.path = world, world.get_map(), vehicle, path
        self.p = params or Params()
        self.lim = VehicleLimits(vehicle)
        self.max_steer = self.lim.max_steer
        w = vehicle.get_physics_control().wheels
        front = np.mean([[x.position.x, x.position.y] for x in w[:2]], axis=0) / 100.0
        rear = np.mean([[x.position.x, x.position.y] for x in w[2:]], axis=0) / 100.0
        self.L = float(np.hypot(*(front - rear)))
        bb = vehicle.bounding_box
        self.half_w, self.half_l = bb.extent.y, bb.extent.x
        # start: the car may not be on the line (e.g. grid slot in another lane)
        tr = vehicle.get_transform()
        self.idx = path.nearest(tr.location.x, tr.location.y, 0, window=300)
        yaw = path.yaw[self.idx]
        e = (-math.sin(yaw) * (tr.location.x - path.xy[self.idx, 0])
             + math.cos(yaw) * (tr.location.y - path.xy[self.idx, 1]))
        self.offset = self.target = float(np.clip(e, path.rel_lo[self.idx], path.rel_hi[self.idx]))
        self.integral = 0.0
        self.steer = self.throttle = self.brake = 0.0
        self.dbg = {}
        self.plan_ii, self.plan_pts = np.arange(0), np.zeros((0, 2))
        self.a_lat, self.brake_decel = self.p.a_lat, self.lim.brake_decel
        self.t = self.t_replan = 0.0
        self._replan()

    def _replan(self):
        """Speed profile for this car from its physical limits and the estimated grip."""
        p, lim = self.p, self.lim
        self.v_ref = self.path.profile(min(p.v_top, lim.v_top), self.a_lat, lim.accel,
                                       p.brk_frac * self.brake_decel)
        self.plan_lat, self.plan_brk = self.a_lat, self.brake_decel
        self.t_replan = self.t

    # ---------- perception ----------
    def _obstacles(self, ego_xy, ego_yaw, radius):
        """Obstacles near the car as (centre, yaw, extent, velocity, ahead).

        Anything fully behind is ignored (avoiding a rear-end is the follower's job). Obstacles
        alongside are kept only for path choice (do not steer into them) and never make us brake.
        """
        obs = []
        fx, fy = math.cos(ego_yaw), math.sin(ego_yaw)
        for a in self.world.get_actors():
            if a.id == self.car.id or not a.type_id.startswith(("vehicle.", "walker.", "static.prop")):
                continue
            t = a.get_transform()
            dx, dy = t.location.x - ego_xy[0], t.location.y - ego_xy[1]
            if math.hypot(dx, dy) > radius:
                continue
            bb, v = a.bounding_box, a.get_velocity()
            along = dx * fx + dy * fy  # longitudinal position in the ego frame
            if along + bb.extent.x < -self.half_l:
                continue
            c = t.transform(bb.location)
            obs.append((np.array([c.x, c.y]), math.radians(t.rotation.yaw),
                        np.array([bb.extent.x, bb.extent.y]), np.array([v.x, v.y]),
                        along - bb.extent.x > self.half_l))
        return obs

    # ---------- evaluation of a candidate offset ----------
    def _candidate(self, ii, off_tar, v, obs):
        p = self.p
        path = self.path
        d = (ii - ii[0]) * path.ds
        blend = np.clip(d / (14.0 + 1.8 * v), 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        off = self.offset + (off_tar - self.offset) * blend
        off = np.clip(off, path.rel_lo[ii], path.rel_hi[ii])  # stay on the road
        pts = np.stack([path.xy[ii, 0] - np.sin(path.yaw[ii]) * off,
                        path.xy[ii, 1] + np.cos(path.yaw[ii]) * off], axis=1)
        v_pred = np.maximum(0.5 * (v + self.v_ref[ii]), 2.0)
        t = np.concatenate([[0.0], np.cumsum(path.ds / v_pred[:-1])])
        yaw = path.yaw[ii]
        r_ego = self.half_w + p.margin
        cost, gap, v_lead, side = 0.0, np.inf, 0.0, False
        # circles along the front half of the car (rear contacts are the follower's problem)
        for sh in (0.0, 0.5 * self.half_l, self.half_l):
            cp = pts + sh * np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
            for c, oy, ext, ov, ahead in obs:
                pc = c[None, :] + t[:, None] * ov[None, :]
                lx = (cp - pc)
                co, si = math.cos(oy), math.sin(oy)
                ax = np.maximum(np.abs(lx[:, 0] * co + lx[:, 1] * si) - ext[0], 0)
                ay = np.maximum(np.abs(-lx[:, 0] * si + lx[:, 1] * co) - ext[1], 0)
                dist = np.hypot(ax, ay)
                bad = np.nonzero(dist < r_ego)[0]
                if bad.size and not ahead:
                    side = True
                elif bad.size and d[bad[0]] < gap:
                    gap = d[bad[0]] - sh - self.half_l
                    tan = np.array([math.cos(yaw[bad[0]]), math.sin(yaw[bad[0]])])
                    v_lead = max(0.0, float(ov @ tan))
        cost += 0.2 * abs(off_tar) + 0.3 * abs(off_tar - self.target)
        if side:  # would steer into a car alongside
            cost += 80.0
        if np.isfinite(gap):  # blocked ahead: prefer any free offset (overtake), else the longest gap
            cost += 60.0 + max(0.0, 100.0 - gap)
        return cost, pts, gap, v_lead

    # ---------- adaptation to the physics engine ----------
    def _adapt(self, v, beta, out, yaw, dt):
        p = self.p
        kap = abs(self.path.kappa[self.idx])
        if kap > 0.008 and v > 8.0:  # cornering: search for the grip limit
            if abs(beta) > p.beta_max or out > 0.3:
                self.a_lat *= 1.0 - p.adapt_dn * dt
            elif abs(beta) < 0.5 * p.beta_max and out < 0.05 and v > 0.93 * math.sqrt(self.a_lat / kap):
                self.a_lat *= 1.0 + p.adapt_up * dt
            self.a_lat = float(np.clip(self.a_lat, p.a_lat_min, p.a_lat_max))
        if self.brake > 0.8 and self.throttle == 0.0 and v > 5.0:  # measured real braking
            acc = self.car.get_acceleration()
            a_meas = -(acc.x * math.cos(yaw) + acc.y * math.sin(yaw)) / self.brake
            if 0.5 * self.lim.brake_decel < a_meas < 3.0 * self.lim.brake_decel:
                self.brake_decel = 0.97 * self.brake_decel + 0.03 * a_meas
        changed = (abs(self.a_lat / self.plan_lat - 1) > 0.03
                   or abs(self.brake_decel / self.plan_brk - 1) > 0.05)
        if changed and self.t - self.t_replan > 1.0:
            self._replan()

    # ---------- control step ----------
    def step(self, dt):
        p, path = self.p, self.path
        tr, vel = self.car.get_transform(), self.car.get_velocity()
        x, y, yaw = tr.location.x, tr.location.y, math.radians(tr.rotation.yaw)
        v = math.hypot(vel.x, vel.y)
        self.t += dt
        self.idx = path.nearest(x, y, self.idx)
        a_safe = p.safe_frac * self.brake_decel

        horizon = float(np.clip(4.0 * v + v * v / (2 * a_safe), 30.0, 150.0))
        n = int(horizon / path.ds)
        ii = np.arange(self.idx, min(self.idx + n, len(path)))
        if len(ii) < 3:
            return carla.VehicleControl(brake=1.0, hand_brake=True), True

        obs = self._obstacles((x, y), yaw, horizon + 20.0)
        best = None
        for o in p.offsets:
            res = self._candidate(ii, o, v, obs)
            if res and (best is None or res[0] < best[1][0]):
                best = (o, res)
        if best is None:  # no valid offset: brake on the path
            best = (0.0, (0.0, path.xy[ii], 0.0, 0.0))
        self.target, (_, pts, gap, v_lead) = best
        self.plan_ii, self.plan_pts = ii, pts  # chosen local trajectory (for visualization)
        step = p.lat_rate * dt
        self.offset += float(np.clip(self.target - self.offset, -step, step))

        # lateral: pure pursuit towards a point at distance l on the chosen path
        l = float(np.clip(p.la0 + p.la_k * v, p.la0, p.la_max))
        rel = pts - np.array([x, y])
        dist = np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(dist >= l)) if np.any(dist >= l) else len(pts) - 1
        alpha = math.atan2(rel[k, 1], rel[k, 0]) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        delta = math.atan2(2 * self.L * math.sin(alpha), max(dist[k], 1e-3))
        # drift: if the car travels in a different direction than it points, counter-steer
        beta = 0.0
        if v > 4.0:
            beta = (math.atan2(vel.y, vel.x) - yaw + math.pi) % (2 * math.pi) - math.pi
            beta = float(np.clip(beta, -0.8, 0.8))
            delta += p.k_slip * beta
        # the engine reduces max steering with speed (steering_curve)
        steer = float(np.clip(delta / (self.max_steer * self.lim.steer_factor(v)), -1, 1))

        # target speed: curvature profile vs. safe speed
        j = min(self.idx + int(v * 0.4 / path.ds) + 1, len(path) - 1)
        v_t = float(self.v_ref[self.idx:j + 1].min())
        if np.isfinite(gap):
            room = max(gap - p.d_min, 0.0)
            v_t = min(v_t, math.sqrt(v_lead ** 2 + 2 * a_safe * room))
        e = (-math.sin(path.yaw[self.idx]) * (x - path.xy[self.idx, 0])
             + math.cos(path.yaw[self.idx]) * (y - path.xy[self.idx, 1]))
        out = max(e - path.rel_hi[self.idx], path.rel_lo[self.idx] - e, 0.0)  # m outside the safe band
        self._adapt(v, beta, out, yaw, dt)
        self.dbg = dict(v=v, v_t=v_t, gap=gap, off=self.offset, idx=self.idx, out=out,
                        beta=beta, a_lat=self.a_lat, brk=self.brake_decel)

        # feedforward: deceleration required by the profile slightly ahead (actuator lag)
        i0 = min(self.idx + int(v * p.preview / path.ds), len(path) - 2)
        a_ff = v * (self.v_ref[i0 + 1] - self.v_ref[i0]) / path.ds
        err = v_t - v
        throttle = brake = 0.0
        if a_ff > -0.5 and err > -0.5:
            self.integral = float(np.clip(self.integral + max(err, 0) * dt, 0, 5))
            throttle = float(np.clip(p.kp_thr * err + 0.08 * self.integral, 0, 1))
        else:
            self.integral = 0.0
            brake = float(np.clip(-a_ff / self.brake_decel + p.kp_brk * max(-err, 0), 0, 1))
        if np.isfinite(gap) and gap < p.d_min:
            throttle, brake = 0.0, 1.0
        done = self.idx >= len(path) - 3
        emergency = done or (np.isfinite(gap) and gap < p.d_min)
        # smoothing: rate limits on steering (lower at high speed) and pedals
        sr = p.steer_rate_hi + (p.steer_rate - p.steer_rate_hi) / (1.0 + (v / 12.0) ** 2)
        self.steer += float(np.clip(steer - self.steer, -sr * dt, sr * dt))
        pr = p.pedal_rate * dt
        self.throttle += float(np.clip(throttle - self.throttle, -pr, pr))
        self.brake = brake if emergency or brake > self.brake else self.brake + float(np.clip(brake - self.brake, -pr, pr))
        if emergency:
            self.throttle = 0.0
        return carla.VehicleControl(throttle=self.throttle, steer=self.steer, brake=self.brake), done
