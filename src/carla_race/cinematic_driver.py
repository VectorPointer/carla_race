"""Driving policy used only by the Town04 cinematic race.

Physics, LiDAR, grip adaptation and lateral controllers come from driver.py.
Launch handling, obstacle decisions, pedal policy, drive-on speed profiles and
optional pack pacing live here so the original race keeps its driving policy.
"""
import math
from dataclasses import asdict, dataclass

import carla
import numpy as np

from carla_race.driver import (
    Driver, MPCDriver, NonlinearStateFeedbackDriver, Params, StateFeedbackDriver,
)
from carla_race.perception import Lidar, LidarConfig, LidarSpec


@dataclass
class CinematicParams(Params):
    launch_grace: float = 4.0
    launch_hold: float = 11.0
    race_tactics: bool = True
    margin: float = 0.8          # m, lateral clearance to rivals: more room means fewer shunts side by side
    follow_frac: float = 0.4     # fraction of max braking used to settle behind a car (organic, not last-moment)
    follow_gap: float = 2.5      # m, stand-off behind a moving car at rest ...
    follow_time: float = 0.12    # ... plus this many s of speed (about 4 m at 45 km/h, 6 m at 100)
    young_track_hits: int = 10   # detections before a 'static' track is trusted to really be static
    young_track_speed: float = 0.9   # assumed speed of an unconfirmed track, relative to ours
    traffic_brake_max: float = 0.55  # pedal limit for plain traffic braking; emergencies still use 1.0


class CinematicDriver(Driver):
    """Pure pursuit with the separate cinematic launch, overtaking and pedal policy."""

    def __init__(self, world, vehicle, path, params=None, dt=0.05):
        self.race_speed_cap = math.inf
        self.race_boost = 1.0  # chasers trade a little extra pace for a closing gap (set by PackPace)
        if params is None:
            params = CinematicParams()
        elif not isinstance(params, CinematicParams):
            params = CinematicParams(**asdict(params))
        super().__init__(world, vehicle, path, params=params, dt=dt)
        self.rear_lidar = None
        self.race_rear_tracks = []
        self.race_offset_target, self.race_intent = None, "race"
        self.tactic_until, self.defend_next = 0.0, 0.0
        if params.race_tactics:
            rear = LidarSpec("race_rear", 180.0, 45.0, 100.0, .7, 16, 2.0, -12.0)
            self.rear_lidar = Lidar(world, vehicle, path, dt, LidarConfig(sensors=(rear,)))

    def destroy(self):
        if self.rear_lidar is not None:
            self.rear_lidar.destroy()
        super().destroy()

    def _race_tactic(self, ii, speed, obs):
        """Choose an early passing lane or one defensive move from LiDAR tracks.

        A defender may cover an approaching car once, while it is still behind.
        It must hold its line once that car is alongside. Candidate collision and
        grip costs still decide whether the requested lane is actually usable.
        """
        if not self.p.race_tactics or self.t < self.p.launch_hold or speed < 8:
            self.race_offset_target, self.race_intent = None, "race"
            return
        path = self.path
        s_now = path.s[self.idx]
        look = ii[(ii - ii[0]) * path.ds <= 35]
        lo, hi = float(path.rel_lo[look].max()), float(path.rel_hi[look].min())
        tangent = np.array([math.cos(path.yaw[self.idx]), math.sin(path.yaw[self.idx])])
        normal = np.array([-tangent[1], tangent[0]])
        rear = getattr(self, "race_rear_tracks", [])
        alongside = any(track['s'][1] >= s_now - self.half_l - 1
                        and track['s'][0] <= s_now + self.half_l + 1
                        and np.linalg.norm(track['v']) > 4 for track in rear)
        beside = alongside or any(not ahead and np.linalg.norm(velocity) > 4
                                 for _, _, _, velocity, ahead in obs)
        if beside:
            self.race_offset_target = float(np.clip(self.offset, lo, hi))
            self.race_intent, self.tactic_until = 'alongside', self.t + .8
            return
        if self.t < self.tactic_until:
            return
        self.race_offset_target, self.race_intent = None, "race"
        if lo >= hi:
            return
        leaders = []
        for center, yaw, extent, velocity, ahead in obs:
            delta = center - path.xy[self.idx]
            distance, rival_speed = float(delta @ tangent), float(velocity @ tangent)
            if ahead and 8 < distance < 65 and rival_speed > 4 and rival_speed < speed + 2:
                leaders.append((distance, float(delta @ normal), extent))
        if leaders:
            _, rival_offset, extent = min(leaders, key=lambda item: item[0])
            clearance = self.half_w + float(extent[1]) + self.p.margin + .35
            targets = [rival_offset - clearance, rival_offset + clearance]
            targets = [o for o in targets if lo <= o <= hi]
            if targets:
                self.race_offset_target = min(targets, key=lambda o: abs(o - self.offset))
                self.race_intent, self.tactic_until = "attack", self.t + 3.5
                return
        if self.t < self.defend_next or alongside or max(abs(path.kappa[look])) > .008:
            return
        threats = [track for track in rear
                   if 18 < s_now - track['s'][1] < 40
                   and float(track['v'] @ tangent) > speed + .5
                   and (s_now - track['s'][1]) / (float(track['v'] @ tangent) - speed) > 2.5]
        if threats:
            threat = min(threats, key=lambda track: s_now - track['s'][1])
            cover = float((threat['xy'] - path.xy[self.idx]) @ normal)
            self.race_offset_target = float(np.clip(cover, lo, hi))
            self.race_intent, self.tactic_until, self.defend_next = "defend", self.t + 2.5, self.t + 9

    def _replan(self):
        """Speed profile for this car from its physical limits and the estimated grip, which it
        uses harder in corners with room on the outside."""
        p, lim = self.p, self.lim
        idx = np.arange(len(self.path))
        a_lat = self.a_lat * (1.0 + p.slide_bonus * self._slide_frac(self._room_out(idx)))
        v_top, brk = min(p.v_top, lim.v_top), p.brk_frac * self.brake_decel
        self.v_ref = self.path.profile(v_top, a_lat, self._accel, brk, v_end=math.inf)
        # without the bonus: near obstacles the car must follow its manoeuvre, not slide wide
        self.v_ref_tight = self.path.profile(v_top, self.a_lat, self._accel, brk, v_end=math.inf)
        self.plan_lat, self.plan_brk, self.plan_acc = self.a_lat, self.brake_decel, self.accel_scale
        self.t_replan = self.t
        self.n_replan = getattr(self, "n_replan", -1) + 1


    def _obstacles(self, frame, radius):
        """Obstacles perceived by the LiDAR as (centre, yaw, extent, velocity, ahead).

        Order along the route comes from the road frame of the detections: measuring progress on
        the route makes it antisymmetric between two cars, so they cannot both yield and deadlock.
        Anything fully behind is ignored (avoiding a rear-end is the follower's job). Obstacles
        alongside are kept only for path choice (do not steer into them) and never make us brake.
        """
        if getattr(self, 'rear_lidar', None) is not None:
            self.race_rear_tracks = self.rear_lidar.update(frame, self.idx)
        s_ego = self.path.s[self.idx]
        obs, seen, zone = [], [], []
        ego_v = self.car.get_velocity()
        for t in self.lidar.update(frame, self.idx):
            if t.get("static") and t["hits"] < self.p.young_track_hits and math.hypot(ego_v.x, ego_v.y) > 3.0:
                # The tracker takes a moment to see motion: a car that has just appeared is not a
                # wall. Until confirmed, assume it moves with us rather than braking to a stop.
                t = dict(t, v=np.array([ego_v.x, ego_v.y]) * self.p.young_track_speed)
            s_lo, s_hi = t["s"]
            if s_hi < s_ego - self.half_l or s_lo > s_ego + radius:
                continue
            ahead = self._track_ahead(t, s_ego)
            obs.append((t["xy"], t["yaw"], t["ext"], t["v"], ahead))
            if ahead:
                zone.append((s_lo, s_hi, len(obs) - 1))
            z0, top = t["z"]
            seen.append(dict(id=t["id"], c=(t["xy"][0], t["xy"][1], z0 + 0.5 * top), yaw=t["yaw"],
                             ext=(t["ext"][0], t["ext"][1], 0.5 * top), v=tuple(t["v"]), ahead=ahead))
        self.seen, self.sense_radius = seen, min(radius, self.lidar.cfg.range)  # for visualization
        self.obs_zone = zone
        return obs

    def _track_ahead(self, track, s_ego):
        """An adjacent nose a metre in front is still alongside, not a leader.

        Its body must block lateral merging, without imposing a follow/stop
        target on the car in the other lane. Same-lane obstructions still brake.
        """
        normal = np.array([-math.sin(self.path.yaw[self.idx]), math.cos(self.path.yaw[self.idx])])
        lateral = abs(float((track['xy'] - np.array(self.pose[:2])) @ normal))
        alongside = (track['s'][0] < s_ego + self.half_l + .5
                     and lateral > self.half_w + .6 * float(track['ext'][1]))
        return not alongside and .5 * sum(track['s']) > s_ego + .3


    def _prediction_times(self, ii, speed):
        """Reachable arrival times instead of an instant jump to racing speed.

        In particular, the rear grid row cannot reach its leader in half a second
        from rest. Overestimating that motion triggered unnecessary escape swerves.
        """
        distance = (ii - ii[0]) * self.path.ds
        acceleration = float(np.clip(self._accel(speed), .5, 8.0))
        reachable = np.sqrt(speed * speed + 2 * acceleration * distance)
        planned = np.minimum(self.v_ref[ii], self.race_speed_cap)
        predicted = np.maximum(np.minimum(reachable, planned), .1)
        predicted[0] = max(speed, .1)
        segments = 2 * self.path.ds / (predicted[:-1] + predicted[1:])
        return np.concatenate([[0.0], np.cumsum(segments)])


    def _imminent_conflict(self, gap, speed, leader_speed):
        # `gap` comes from inflated predicted envelopes; overlap by itself does
        # not mean a rear-end is imminent when the other car is pulling away.
        return np.isfinite(gap) and gap < self.p.d_min and speed > leader_speed + .5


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
        t = self._prediction_times(ii, v)
        # where the car will really be: the plan plus the current tracking error (the car may be
        # metres wide of it after a fast corner), which the controller takes ~track_tau s to remove
        off_car = off + self.track_err * (0.5 + 0.5 * np.exp(-t / p.track_tau))  # half may persist
        pts_car = np.stack([path.xy[ii, 0] - np.sin(path.yaw[ii]) * off_car,
                            path.xy[ii, 1] + np.cos(path.yaw[ii]) * off_car], axis=1)
        yaw = path.yaw[ii]
        r_ego = self.half_w + p.margin
        cost, gap, v_lead, side, hits, clear = 0.0, np.inf, 0.0, False, set(), np.inf
        predicted_obstacles = []
        for c, oy, ext, ov, ahead in obs:
            oi = path.nearest(float(c[0]), float(c[1]), self.idx, window=int(200 / path.ds))
            tangent = np.array([math.cos(path.yaw[oi]), math.sin(path.yaw[oi])])
            relative = c - path.xy[oi]
            os = path.s[oi] + float(relative @ tangent)
            along_speed = max(0.0, float(ov @ tangent))
            pc = c[None, :] + t[:, None] * ov[None, :]
            physical_gap = os - path.s[self.idx] - self.half_l - float(ext[0])
            predicted_obstacles.append((pc, oy, ext, ahead, physical_gap, along_speed))
        # circles along the front half of the car (rear contacts are the follower's problem)
        for sh in (0.0, 0.5 * self.half_l, self.half_l):
            cp = pts_car + sh * np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
            for k, (pc, oy, ext, ahead, physical_gap, along_speed) in enumerate(predicted_obstacles):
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
                elif bad.size and physical_gap < gap:
                    # Braking uses CURRENT bumper clearance, not the distance
                    # travelled by ego at a future predicted contact. Mixing
                    # those quantities caused emergency stops metres too early.
                    gap, v_lead = physical_gap, along_speed
        # Return to the racing line when free; tactical requests below can
        # prefer a clear passing lane while the manoeuvre is useful.
        cost += 0.4 * abs(off_tar) + 0.1 * abs(off_tar - self.target)
        # quick swerves use up grip: only worth it when the gentle ones are blocked (only the lateral
        # acceleration beyond that of the gentle manoeuvre counts, or the car would never come back)
        gentle = 5.0 + 2.0 * v
        a_extra = 6.0 * abs(off_tar - o0) * v * v * max(1.0 / length ** 2 - 1.0 / gentle ** 2, 0.0)
        cost += p.swerve_cost * a_extra / self.a_lat
        # perception grows obstacles as more of them is seen: pass with room to spare when there is
        cost += p.clear_cost * min(max(p.clear_want - clear, 0.0), p.clear_want)
        if side:  # would steer into a car alongside
            # Moving into an occupied adjacent lane must always cost more than
            # staying behind and braking (the ahead-conflict cost is at most 160).
            cost += 1000.0
        if np.isfinite(gap):  # blocked ahead: prefer any free offset (overtake), else the longest gap
            cost += 60.0 + max(0.0, 100.0 - gap)
        target = getattr(self, 'race_offset_target', None)
        if target is not None and getattr(self, 'race_intent', '') == 'alongside':
            # Even when both candidate envelopes touch at the current instant,
            # keep the present lane. Equal side-conflict costs must not make a
            # return to offset zero cheaper than holding alongside a rival.
            cost += 8.0 * abs(off_tar - target)
        if target is not None and not side and not np.isfinite(gap):
            cost -= 8.0 * max(0.0, 1.0 - abs(off_tar - target) / 2.0)
        return cost, pts, gap, v_lead, hits, off


    def _choose(self, ii, v, obs):
        """Best lateral manoeuvre: the one in progress, continued; new gentle ones towards the other
        offsets; quicker ones only if every gentle one is blocked (the car would have to brake).
        Returns ((manoeuvre, candidate result), hits of the racing line)."""
        p, path, man = self.p, self.path, self.man
        self._race_tactic(ii, v, obs)
        best = (man, self._candidate(ii, man["target"], v, obs, man["length"], man))
        line_hits = best[1][4] if man["target"] == 0.0 else set()
        # standing start: stay in the grid lane and follow the car ahead; only a close obstacle
        # justifies a swerve before the field has spread out
        if self.t < p.launch_hold and not best[1][2] < 10.0:
            return best, line_hits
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
            if self.t < p.launch_grace:
                self.stuck_t = 0.0
                return None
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


    def _pedal_targets(self, speed, target, profile_speed, feedforward, reason, dt):
        """Brake for a binding speed target or a nearby planned braking zone.

        A low traffic target must not activate feedforward from a much faster,
        unrelated part of the corner profile. Small overspeed is handled by lifting.
        """
        p = self.p
        error = target - speed
        on_profile = speed >= profile_speed - p.ff_band
        corner_decel = max(-feedforward, 0.0) if on_profile else 0.0
        band = .35 if reason == "traffic" else 1.2
        brake_for_target = error < -band
        brake_for_corner = corner_decel > p.ff_dead
        if brake_for_target or brake_for_corner:
            self.integral = 0.0
            brake = float(np.clip(corner_decel / self.brake_decel + p.kp_brk * max(-error, 0), 0, 1))
            if reason == "traffic":
                brake = min(brake, p.traffic_brake_max)
            return 0.0, brake, reason if brake_for_target else "corner"
        if error <= 0:
            self.integral = 0.0
            return 0.0, 0.0, "none"
        self.integral = float(np.clip(self.integral + error * dt, 0, 5))
        return float(np.clip(p.kp_thr * error + .08 * self.integral, 0, 1)), 0.0, "none"


    def _pace_throttle(self, throttle, speed):
        """Cinematic grouping only lifts the accelerator; brakes remain the driver's.

        A leader coasts as it reaches the organiser's target. Following cars keep
        their own targets and can pass whenever the LiDAR finds a clear route.
        """
        if not math.isfinite(self.race_speed_cap):
            return throttle
        # Accelerate normally up to the high-speed target. Only leaders already
        # exceeding it lift; following cars have an unlimited race_speed_cap.
        fraction = float(np.clip(1.0 - (speed - self.race_speed_cap) / 2.0, 0.0, 1.0))
        return throttle * fraction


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
        prof = self.v_ref * getattr(self, 'race_boost', 1.0)  # Pacing reduces throttle below; it never requests braking.
        v_t = float(prof[self.idx:j + 1].min())
        speed_reason = "corner"
        # around obstacles ahead, no slide bonus (a car sliding wide does not follow its
        # manoeuvre), reached with a gentle ramp from where they are seen: switching the whole
        # profile at once braked hard in mid-corner, which made the car run wide anyway
        s_now = path.s[self.idx]
        for s_lo, s_hi, obstacle_index in self.obs_zone:
            # A rival avoided by the selected passing path must not keep imposing
            # its restrictive approach profile after a clear route has been found.
            if obstacle_index not in hits:
                continue
            a, b = np.searchsorted(path.s, [s_lo - p.zone_before, s_hi + p.zone_after])
            a = max(int(a), self.idx)
            if b > a:
                d = path.s[a:b] - s_now
                tight_target = float(np.sqrt(self.v_ref_tight[a:b] ** 2
                                              + 2.0 * p.zone_brake * self.brake_decel * d).min())
                if tight_target < v_t:
                    v_t, speed_reason = tight_target, "corner_near_rival"
        if np.isfinite(gap):
            # the chosen trajectory is blocked only when every option is: if what blocks it is not
            # moving, wait well short of it instead of nosing in
            # A stationary starting grid is about to move together: avoid the cascade of
            # six-metre stand-offs and reversing that used to strand the last car at green.
            stand_off = p.d_block if v_lead < 1.0 and self.t >= p.launch_grace else p.d_min
            if v_lead >= 1.0:
                stand_off = max(stand_off, p.follow_gap + p.follow_time * v)
            room = max(gap - stand_off, 0.0)
            # settle behind the car with a comfortable deceleration; the hard stop stays for emergencies
            self.v_cap = math.sqrt(v_lead ** 2 + 2 * p.follow_frac * a_safe * room)
            if self.v_cap < v_t:
                v_t, speed_reason = self.v_cap, "traffic"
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
        self.dbg['race_intent'] = getattr(self, 'race_intent', 'race')
        self.dbg['race_speed_cap'] = self.race_speed_cap
        ctl = self._recover(x, y, v, v_t, gap, alpha, e, dt, done=self.idx >= len(path) - 3)
        self.dbg["mode"] = "reverse" if self.rev else "race"
        if ctl is not None:
            self.dbg["brake_reason"] = "recovery"
            return ctl, False

        # feedforward: deceleration required by the profile slightly ahead (actuator lag),
        # averaged over ~2 m so the discrete profile does not make the pedal chatter
        i0 = min(self.idx + int(v * p.preview / path.ds), len(path) - 2)
        i1 = min(i0 + max(1, int(round(2.0 / path.ds))), len(path) - 1)
        a_ff = v * (prof[i1] - prof[i0]) / ((i1 - i0) * path.ds)
        throttle, brake, brake_reason = self._pedal_targets(
            v, v_t, float(prof[i0]), a_ff, speed_reason, dt)
        self.dbg["brake_reason"] = brake_reason
        if self.accel_cmd is not None:  # the controller commands the acceleration directly
            a = self.accel_cmd
            if a > 0.0:
                throttle, brake = float(np.clip(a / max(float(self._accel(v)), 1.0), 0.0, 1.0)), 0.0
            elif a < -p.ff_dead:  # milder deceleration: coast (drag and engine braking)
                throttle, brake = 0.0, float(np.clip(-a / self.brake_decel, 0.0, 1.0))
            else:
                throttle = brake = 0.0
        throttle = self._pace_throttle(throttle, v)
        if math.isfinite(self.race_speed_cap) and v > self.race_speed_cap + 2.0 and brake < .05:
            brake = min(.3, .06 * (v - self.race_speed_cap))  # coasting is too slow to close a big gap
        collision_risk = self._imminent_conflict(gap, v, v_lead)
        if collision_risk:
            throttle, brake = 0.0, 1.0
            self.dbg["brake_reason"] = "collision_risk"
        done = self.idx >= len(path) - 3
        emergency = done or collision_risk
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


class CinematicStateFeedbackDriver(CinematicDriver, StateFeedbackDriver):
    """Cinematic policy with the shared linear state-feedback steering."""


class CinematicNonlinearStateFeedbackDriver(CinematicDriver, NonlinearStateFeedbackDriver):
    """Cinematic policy with the shared nonlinear state-feedback steering."""


class CinematicMPCDriver(CinematicDriver, MPCDriver):
    """Cinematic policy with the shared MPC steering and solver initialization."""
