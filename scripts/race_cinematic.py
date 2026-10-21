"""Town04 cinematic race, with mixed vehicles, race direction and optional film recording.

This entry point keeps the video features separate from the original scripts/race.py.
The default circuit uses A* between fixed checkpoints to preserve its shape.

Keys (with focus on the pygame window, as in manual_control.py):
  C          CARLA spectator camera: free / follow the selected car
  TAB        select next car
  + / -      speed up / slow down the simulation (x0.1 ... x8, and "max")
  L          show / hide the trajectories in the pygame window
  K          show / hide the trajectories in the CARLA server window (debug lines, off by default)
  A          show / hide the A* route nodes (waypoints the planner consumes; yellow = junction)
  S          show / hide what the selected car perceives with its LiDARs (point cloud, detected
             objects as 3D boxes with their predicted motion, top-down radar with each field of view)
  M          autonomous / manual driving of the selected car
             manual: arrows UP throttle, DOWN brake, LEFT/RIGHT steer, R reverse gear, B handbrake
             (switching to another car with TAB gives the car back to the autonomous driver)
  T          start / stop recording telemetry (each recorded stretch is a segment in runs/)
  P, SPACE   pause
  ESC, Q     quit
"""
import argparse
import itertools
import math
import os
import random
import time

import carla
import numpy as np
import pygame

from carla_race.connection import connect
from carla_race.finish import FinishLine
from carla_race.cinematic_driver import (
    CinematicDriver as Driver,
    CinematicMPCDriver as MPCDriver,
    CinematicNonlinearStateFeedbackDriver as NonlinearStateFeedbackDriver,
    CinematicParams as Params,
    CinematicStateFeedbackDriver as StateFeedbackDriver,
)
from carla_race.planner import long_route, plan
from carla_race.telemetry import Telemetry

DT = 0.05
STALL_TIME = 20.0    # s of simulation in the same spot after which a car is stuck and the run ends
STALL_RADIUS = 3.0   # m
SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]
PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "params.json")
RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")
CARS = ["vehicle.ford.mustang", "vehicle.audi.tt", "vehicle.tesla.cybertruck", "vehicle.dodge.charger_police_2020"]
# Available controller classes; --drivers selects the assignment (default: all Driver).
DRIVER_CLASSES = [Driver, StateFeedbackDriver, NonlinearStateFeedbackDriver, MPCDriver]


def chase_camera(world, tr):
    """CARLA spectator 12 m behind and 6 m above the car."""
    f = tr.get_forward_vector()
    world.get_spectator().set_transform(carla.Transform(
        tr.location + carla.Location(x=-12 * f.x, y=-12 * f.y, z=6),
        carla.Rotation(pitch=-18, yaw=tr.rotation.yaw)))


def spawn_traffic(world, tm, n, exclude, rng):
    bps = [b for b in world.get_blueprint_library().filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
    pts = [s for s in world.get_map().get_spawn_points()
           if all(s.location.distance(e) > 15 for e in exclude)]
    rng.shuffle(pts)
    cars = []
    for s in pts[:n]:
        c = world.try_spawn_actor(rng.choice(bps), s)
        if c:
            c.set_autopilot(True, tm.get_port())
            tm.vehicle_percentage_speed_difference(c, rng.uniform(20, 60))
            cars.append(c)
    return cars


def spawn_obstacles(world, path, n, rng, life_time):
    """Static barricades across the racing line, spread along the route.

    Each barricade blocks the line with two barriers placed across the road and leaves a gap on
    the side with more room, so the cars have to swerve. They are marked with a red debug point.
    """
    bpl = world.get_blueprint_library()
    barrier, cone = bpl.find("static.prop.streetbarrier"), bpl.find("static.prop.constructioncone")
    wmap, props, placed = world.get_map(), [], []
    need = 3.2  # m of room for the car axis beside the barricade
    cands = list(range(200, len(path) - 100, 20))
    rng.shuffle(cands)
    for i in cands:
        if len(placed) >= n:
            break
        if any(abs(i - j) < 150 for j in placed):
            continue
        room_l, room_r = -path.rel_lo[i], path.rel_hi[i]
        if max(room_l, room_r) < need:
            continue
        gap_dir = 1.0 if room_r >= room_l else -1.0  # +1: gap on the right
        yaw = path.yaw[i]
        u = (-np.sin(yaw), np.cos(yaw))
        for off, bp in ((-0.65 * gap_dir, barrier), (-1.95 * gap_dir, barrier), (0.75 * gap_dir, cone)):
            x, y = path.xy[i, 0] + u[0] * off, path.xy[i, 1] + u[1] * off
            wp = wmap.get_waypoint(carla.Location(x, y, path.z[i]))
            z = wp.transform.location.z if wp else path.z[i]
            tf = carla.Transform(carla.Location(x, y, z + 0.05), carla.Rotation(yaw=np.degrees(yaw) + 90.0))
            p = world.try_spawn_actor(bp, tf)
            if p:
                props.append(p)
        world.debug.draw_point(carla.Location(path.xy[i, 0], path.xy[i, 1], path.z[i] + 2.5),
                               size=0.25, color=carla.Color(255, 0, 0), life_time=life_time)
        placed.append(i)
    print(f"Obstacles: {len(placed)} barricades ({len(props)} props) at "
          f"{', '.join(f'{path.s[i]:.0f}' for i in sorted(placed))} m")
    return props


def grid(world, start, n, layout="paired", row_gap=8.0):
    """Two-wide grid where the road allows it, with a single-file option.

    Paired rows are eight metres apart; every car is held until the same green tick.
    """
    wp0 = world.get_map().get_waypoint(start.location)
    if wp0 is None:
        raise RuntimeError(f"start location {start.location} is not on a drivable lane; pick another --start")
    slots, row = [], wp0
    while len(slots) < n:
        lanes = [row]
        if layout == "paired":
            for neighbor in (row.get_left_lane(), row.get_right_lane()):
                if (neighbor and neighbor.lane_type == carla.LaneType.Driving
                        and neighbor.lane_id * row.lane_id > 0):
                    lanes.append(neighbor)
                    break
        slots.extend(lanes[:n - len(slots)])
        prev = row.previous(row_gap if layout == "paired" else 8.0)
        if not prev:
            break
        row = prev[0]
    if not slots:
        raise RuntimeError("could not build a starting grid at this location")
    out = []
    for wp in slots[:n]:
        t = wp.transform
        t.location.z += 0.5
        out.append(t)
    out[0] = carla.Transform(start.location + carla.Location(z=0.3), start.rotation)
    return out


def rearmost(slots, ref):
    """Grid slot furthest back along `ref`'s heading.

    The route must start there: if it started at the front slot, the cars placed behind the start
    line would be left off it (their progress s stays 0, they see a false gap and get stuck).
    """
    fwd = ref.get_forward_vector()
    proj = [(tf.location.x - ref.location.x) * fwd.x + (tf.location.y - ref.location.y) * fwd.y
            for tf in slots]
    return slots[int(np.argmin(proj))]


MODEL_COLORS = {"vehicle.ford.mustang": "220,30,30", "vehicle.audi.tt": "30,90,230"}
COLORS = {"car1": (220, 30, 30), "car2": (30, 90, 230), "car3": (230, 200, 20), "car4": (40, 200, 60)}
LINE_GRAY = (110, 110, 110)
PATH_ALPHA = 35      # the shared racing line is only a faint reference
WORLD_DIM = 0.08     # debug lines in CARLA are emissive: scale colours down so they do not glare
OVERLAY_ALPHA = 90   # transparency of the trajectories drawn over the pygame camera image
# perceived objects: in conflict with the chosen trajectory (braking), forcing a swerve off the
# racing line, alongside (only blocks steering into it), or just tracked ahead
SENSOR_COLORS = {"threat": (255, 40, 40), "avoided": (255, 150, 0), "side": (230, 230, 40), "tracked": (0, 210, 255)}
BOX_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
PREDICT_T = 3.0      # s, horizon of the constant-velocity prediction drawn for each object
NODE_COLORS = {False: (255, 0, 255), True: (255, 220, 0)}  # A* route nodes: road / junction
NODE_RADIUS = 120.0  # m, only the A* nodes around the selected car are drawn


def sensor_status(drv, o):
    if o["id"] in drv.threats:
        return "threat"
    if o["id"] in drv.avoided:
        return "avoided"
    return "tracked" if o["ahead"] else "side"


def sensor_overlays(drv):
    """3D bounding boxes and predicted motion of the objects perceived by a driver."""
    out = []
    for o in drv.seen:
        col = SENSOR_COLORS[sensor_status(drv, o)]
        (cx, cy, cz), (ex, ey, ez), yaw = o["c"], o["ext"], o["yaw"]
        co, si = math.cos(yaw), math.sin(yaw)
        corners = np.array([[cx + sx * ex * co - sy * ey * si, cy + sx * ex * si + sy * ey * co, cz + sz * ez]
                            for sx, sy, sz in itertools.product((-1, 1), repeat=3)])
        out += [(corners[[i, j]], col, 2, 220) for i, j in BOX_EDGES]
        if math.hypot(*o["v"]) > 0.5:
            t = np.linspace(0.0, PREDICT_T, 7)
            out.append((np.column_stack([cx + t * o["v"][0], cy + t * o["v"][1], np.full_like(t, cz + ez + 0.2)]),
                        col, 1, 220))
    return out


def rng_color(name):
    return ",".join(str(c) for c in COLORS.get(name, (240, 240, 240)))


def plan_points(r, step=1):
    """Live local trajectory of a racer as world points (N, 3), slightly above the road."""
    ii, pts = r.drv.plan_ii[::step], r.drv.plan_pts[::step]
    return np.column_stack([pts, r.path.z[ii] + 0.3])


def draw_world_line(world, pts, color, thickness, life_time):
    """Polyline with CARLA debug lines (visible in the server window / spectator)."""
    col = carla.Color(*(int(c * WORLD_DIM) for c in color))
    for p, q in zip(pts[:-1], pts[1:]):
        world.debug.draw_line(carla.Location(*map(float, p)), carla.Location(*map(float, q)),
                              thickness=thickness, color=col, life_time=life_time)


class Racer:
    def __init__(self, world, name, bp_id, spawn, path, params, driver_cls=Driver, dt=DT, stall_time=STALL_TIME):
        bpl = world.get_blueprint_library()
        bp = bpl.find(bp_id)
        if bp.has_attribute("color") and "police" not in bp_id and "cybertruck" not in bp_id:
            # the colour belongs to the model, not to the grid slot
            bp.set_attribute("color", MODEL_COLORS.get(bp_id) or rng_color(name))
        bp.set_attribute("role_name", name)
        self.name, self.car = name, world.try_spawn_actor(bp, spawn)
        if self.car is None:
            raise RuntimeError(f"{name}: spawn point occupied (a previous run may have left actors behind)")
        self.car.apply_control(carla.VehicleControl(brake=1.0))
        if "police" in bp_id:
            self.car.set_light_state(carla.VehicleLightState(carla.VehicleLightState.Special1 | carla.VehicleLightState.Special2))
        self.finish_s, self.drive_on = None, False
        self.finish_line, self.finish_world_time, self._finish_sample = None, None, None
        self.despawned, self.despawn_after, self.despawn_delay = False, 60.0, 2.0
        self.spawn = spawn  # authoritative pose until the actor has ticked (get_transform is not)
        self.col = world.spawn_actor(bpl.find("sensor.other.collision"), carla.Transform(), attach_to=self.car)
        # Collisions are counted as contact episodes, not per sensor tick: the same collision at
        # dt=0.05 and dt=0.1 must count once. `col_events` holds one dict per episode.
        self.hits, self.col_events, self._col_eps = [], [], {}
        self.col.listen(self._on_collision)
        self.driver_cls = driver_cls
        self.path, self.world, self.params = path, world, params
        self.drv, self.t_finish, self.vmax = None, None, 0.0
        # A car that stays within STALL_RADIUS m of the same spot for `stall_time` s of simulation
        # (0 = never) is stuck for good: it is out (DNF) and the whole run ends.
        self.stall_time, self.dnf, self.anchor, self.t_anchor = stall_time, False, None, 0.0
        self.manual = None  # carla.VehicleControl while a human drives, None = autonomous
        self.last_ctl = None
        self.dt = dt

    def _on_collision(self, e):
        """One collision = one contact episode with the same actor (gap < 0.5 s of simulation)."""
        imp = e.normal_impulse
        impulse = math.sqrt(imp.x ** 2 + imp.y ** 2 + imp.z ** 2)
        t, aid = e.timestamp, e.other_actor.id
        ep = self._col_eps.get(aid)
        if ep is not None and t - ep["t1"] <= 0.5:
            ep["t1"], ep["impulse"] = t, max(ep["impulse"], impulse)
            return
        ep = dict(other=e.other_actor.type_id, other_id=aid,
                  other_name=e.other_actor.attributes.get("role_name", ""), impulse=impulse, t0=t, t1=t)
        self._col_eps[aid] = ep
        self.col_events.append(ep)
        self.hits.append(e.other_actor.type_id)

    def start(self, driver_cls=None):
        driver_cls = driver_cls or self.driver_cls
        self.drv = driver_cls(self.world, self.car, self.path, self.params, dt=self.dt)

    def set_manual(self, on):
        if on and self.manual is None:
            self.manual = carla.VehicleControl(brake=1.0)  # start held, the human takes it from here
        elif not on and self.manual is not None:
            self.drv.resume(self.manual)
            self.manual = None

    def drive_manual(self, keys):
        """Keyboard control (as in manual_control.py), rates per simulation step."""
        c = self.manual
        if keys[pygame.K_UP]:
            c.throttle, c.brake = min(c.throttle + 0.1, 1.0), 0.0
        else:
            c.throttle = 0.0
        c.brake = min(c.brake + 0.2, 1.0) if keys[pygame.K_DOWN] else 0.0
        steer = 0.0
        if keys[pygame.K_LEFT]:
            steer = min(c.steer, 0.0) - 2.5 * self.dt
        elif keys[pygame.K_RIGHT]:
            steer = max(c.steer, 0.0) + 2.5 * self.dt
        c.steer = float(np.clip(steer, -0.7, 0.7))
        c.hand_brake = bool(keys[pygame.K_b])
        return c

    @property
    def done(self):
        """Finished or out of the race."""
        return self.t_finish is not None or self.dnf

    def _stalled(self, t):
        """True when the car has not left a STALL_RADIUS circle in `stall_time` s (manual driving
        does not count: the human may stop on purpose)."""
        xy = self.drv.pose[:2]
        if (self.anchor is None or self.manual is not None
                or math.hypot(xy[0] - self.anchor[0], xy[1] - self.anchor[1]) > STALL_RADIUS):
            self.anchor, self.t_anchor = xy, t
        return bool(self.stall_time) and t - self.t_anchor > self.stall_time

    def step(self, t, frame=None, keys=None):
        if self.dnf or self.despawned or (self.t_finish is not None and not self.drive_on):
            return
        if self.t_finish is None and self._stalled(t):
            self.dnf = True
            self.destroy()
            return
        if self.manual is not None:
            done = self.drv.perceive(frame)
            ctl = self.drive_manual(keys) if keys is not None else self.manual
        else:
            ctl, done = self.drv.step(self.dt, frame)
        self.car.apply_control(ctl)
        self.last_ctl = ctl
        self.vmax = max(self.vmax, self.drv.dbg["v"])
        crossed = self.finish_s is not None and self.path.s[self.drv.idx] >= self.finish_s
        crossing = None
        finish_line = getattr(self, 'finish_line', None)
        if self.t_finish is None and finish_line is not None:
            crossed = False
            if self.path.s[self.drv.idx] >= self.finish_s - 30:
                now = self.world.get_snapshot().timestamp.elapsed_seconds
                sample = now, finish_line.front_distance(self.car)
                crossing = finish_line.crossing_time(self._finish_sample, sample)
                self._finish_sample = sample
                crossed = crossing is not None
        if self.t_finish is None and (crossed or done):
            self.t_finish = t if crossing is None else t - (now - crossing)
            self.finish_world_time = crossing
            if not self.drive_on:
                self.destroy()
        if (self.drive_on and self.t_finish is not None and t - self.t_finish >= self.despawn_delay
                and self.path.s[self.drv.idx] >= self.finish_s + self.despawn_after):
            self.destroy()
            self.despawned = True

    def destroy(self):
        if self.drv:
            self.drv.destroy()
        for a in (self.col, self.car):
            if a.is_alive:
                a.destroy()


def spawn_racers(world, n, car_ids, slots, path, params, driver_classes=None, dt=DT, stall_time=STALL_TIME):
    """Spawn `n` racers, skipping grid slots occupied by leftovers from a previous run."""
    driver_classes = driver_classes or [Driver] * n
    racers, slots = [], iter(slots)
    for i in range(n):
        name = f"car{i + 1}"
        for tf in slots:
            try:
                racers.append(Racer(world, name, car_ids[i % len(car_ids)], tf, path, params,
                                    driver_cls=driver_classes[i], dt=dt, stall_time=stall_time))
                break
            except RuntimeError as e:
                print(f"  {e}; trying the next grid slot")
        else:
            raise RuntimeError(f"no free grid slot left to spawn {name}")
    return racers


class View:
    """Pygame window with a chase camera of the selected car and a HUD."""

    def __init__(self, world, w, h):
        pygame.init()
        pygame.font.init()
        self.world, self.w, self.h = world, w, h
        self.display = pygame.display.set_mode((w, h), pygame.HWSURFACE | pygame.DOUBLEBUF)
        pygame.display.set_caption("carla_race")
        self.font = pygame.font.Font(pygame.font.get_default_font(), 16)
        self.cam, self.frame = None, None
        self.cams = {}
        self.frames = {}
        self.finish_view = False
        self.race_view = False
        self.f = w / (2.0 * np.tan(np.radians(90.0) / 2.0))

    def attach(self, car):
        self.race_view = False
        self.finish_view = False
        if self.cam and self.cam.is_alive:
            self.cam.destroy()
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(self.w))
        bp.set_attribute("image_size_y", str(self.h))
        ext = car.bounding_box.extent
        tf = carla.Transform(carla.Location(x=-2.5 * ext.x, z=3.0 * ext.z), carla.Rotation(pitch=-8.0))
        self.cam = self.world.spawn_actor(bp, tf, attach_to=car, attachment_type=carla.AttachmentType.SpringArmGhost)
        self.cam.listen(self._on_image)

    def attach_finish(self, finish_line):
        self.race_view = False
        if self.cam and self.cam.is_alive:
            self.cam.destroy()
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(self.w))
        bp.set_attribute("image_size_y", str(self.h))
        self.cam = self.world.spawn_actor(bp, finish_line.camera_pose())
        self.cam.listen(self._on_image)
        self.finish_view = True

    def direct_race(self, transform):
        if not self.race_view:
            if self.cam and self.cam.is_alive:
                self.cam.destroy()
            bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(self.w))
            bp.set_attribute("image_size_y", str(self.h))
            self.cam = self.world.spawn_actor(bp, transform)
            self.cam.listen(self._on_image)
            self.finish_view, self.race_view = False, True
        else:
            self.cam.set_transform(transform)

    def attach_all(self, racers):
        bpl = self.world.get_blueprint_library()
        bp = bpl.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(self.w // 3))
        bp.set_attribute("image_size_y", str(self.h // 2))
        bp.set_attribute("fov", "88")
        
        for r in racers:
            ext = r.car.bounding_box.extent
            tf = carla.Transform(carla.Location(x=-2.5 * ext.x, z=3.0 * ext.z), carla.Rotation(pitch=-8.0))
            cam = self.world.spawn_actor(bp, tf, attach_to=r.car, attachment_type=carla.AttachmentType.SpringArmGhost)
            
            def make_callback(car_name):
                def _on_image(image):
                    a = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
                    surf = pygame.surfarray.make_surface(a[:, :, 2::-1].swapaxes(0, 1))
                    self.frames[car_name] = (surf, np.array(image.transform.get_inverse_matrix()))
                return _on_image

            cam.listen(make_callback(r.name))
            self.cams[r.name] = cam

    def _on_image(self, image):
        a = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        surf = pygame.surfarray.make_surface(a[:, :, 2::-1].swapaxes(0, 1))
        self.frame = (surf, np.array(image.transform.get_inverse_matrix()))

    def _project(self, inv, pts):
        """World points (N, 3) -> runs of pixel coordinates in front of the camera."""
        c = inv @ np.column_stack([pts, np.ones(len(pts))]).T  # UE camera frame: x fwd, y right, z up
        ok = c[0] > 0.5
        u = np.clip(self.f * c[1] / np.maximum(c[0], 1e-3) + self.w / 2, -1e4, 1e4)
        v = np.clip(-self.f * c[2] / np.maximum(c[0], 1e-3) + self.h / 2, -1e4, 1e4)
        runs, cur = [], []
        for k in range(len(pts)):
            if ok[k]:
                cur.append((int(u[k]), int(v[k])))
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        return [r for r in runs if len(r) > 1]

    def draw(self, lines, overlays=(), radar=None, points=()):
        """HUD text plus 3D polylines `overlays` = [(points (N, 3), rgb, width, alpha), ...], 3D point
        sets `points` = [(points (N, 3), rgba[, size px]), ...] and an optional top-down sensor panel
        `radar` = (driver, rgb)."""
        frame = self.frame
        if frame is not None:
            self.display.blit(frame[0], (0, 0))
            layer = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
            for pts, color, width, alpha in overlays:
                if len(pts) > 1:
                    for run in self._project(frame[1], pts):
                        pygame.draw.lines(layer, (*color, alpha), False, run, width)
            for pts, rgba, *size in points:
                sz = size[0] if size else 2
                if len(pts):
                    c = frame[1] @ np.column_stack([pts, np.ones(len(pts))]).T
                    ok = c[0] > 0.5
                    u = (self.f * c[1, ok] / c[0, ok] + self.w / 2).astype(int)
                    v = (-self.f * c[2, ok] / c[0, ok] + self.h / 2).astype(int)
                    inside = (u >= 0) & (u < self.w - 1) & (v >= 0) & (v < self.h - 1)
                    for x, y in zip(u[inside], v[inside]):
                        layer.fill(rgba, (x - sz // 2, y - sz // 2, sz, sz))
            self.display.blit(layer, (0, 0))
        else:
            self.display.fill((0, 0, 0))
        box = pygame.Surface((380, 22 * len(lines) + 12))
        box.set_alpha(150)
        self.display.blit(box, (0, 0))
        for i, txt in enumerate(lines):
            self.display.blit(self.font.render(txt, True, (255, 255, 255)), (8, 6 + 22 * i))
        if radar is not None:
            self.radar(*radar)
        pygame.display.flip()

    def draw_grid(self, racers):
        self.display.fill((0, 0, 0))
        n = len(racers)
        cols = 3
        rows = math.ceil(n / cols)
        
        sub_w = self.w // cols
        sub_h = self.h // rows

        for i, r in enumerate(racers):
            cx = (i % cols) * sub_w
            cy = (i // cols) * sub_h
            
            viewport = self.display.subsurface(pygame.Rect(cx, cy, sub_w, sub_h))
            
            if r.name in self.frames:
                surf, _ = self.frames[r.name]
                scaled_surf = pygame.transform.smoothscale(surf, (sub_w, sub_h))
                viewport.blit(scaled_surf, (0, 0))
            else:
                viewport.fill((20, 20, 20))

            driver_name = type(r.drv).__name__ if r.drv else "Manual"
            status = "MANUAL" if r.manual else driver_name
            if r.t_finish is not None:
                status = f"{r.t_finish:.1f}s"
            elif r.dnf:
                status = "DNF"

            label = f"{r.name}: {status}"
            txt_surf = self.font.render(label, True, (255, 255, 255))
            viewport.blit(txt_surf, (8, 8))

        pygame.display.flip()

    def radar(self, drv, color, size=280):
        """Top-down view of the perception of `drv`, heading up, in the bottom-right corner."""
        panel = pygame.Surface((size, size), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 160))
        x0, y0, _, yaw = drv.pose
        r = max(drv.sense_radius, 1.0)
        scale, cx, cy = 0.7 * size / r, size / 2, 0.78 * size
        fx, fy = math.cos(yaw), math.sin(yaw)

        def px(x, y):  # world -> panel (forward = up, right = right)
            dx, dy = x - x0, y - y0
            return cx + (-fy * dx + fx * dy) * scale, cy - (-fx * dx + fy * dy) * scale

        pygame.draw.circle(panel, (90, 90, 90, 255), (int(cx), int(cy)), int(r * scale), 1)
        for frac in (0.25, 0.5, 0.75):
            pygame.draw.circle(panel, (55, 55, 55, 255), (int(cx), int(cy)), int(frac * r * scale), 1)
        fov = pygame.Surface((size, size), pygame.SRCALPHA)  # field of view of each LiDAR
        for sp in drv.lidar.cfg.sensors:
            arc = np.radians(np.linspace(sp.yaw - sp.hfov / 2, sp.yaw + sp.hfov / 2, 16))
            poly = [(cx, cy)] + [(cx + math.sin(a) * sp.range * scale, cy - math.cos(a) * sp.range * scale)
                                   for a in arc]
            pygame.draw.polygon(fov, (60, 140, 255, 40), poly)
            pygame.draw.polygon(fov, (60, 140, 255, 110), poly, 1)
        panel.blit(fov, (0, 0))
        for pts, col in ((drv.lidar.cloud, (110, 110, 110, 255)), (drv.lidar.hits, (255, 255, 255, 255))):
            if len(pts):
                dx, dy = pts[:, 0] - x0, pts[:, 1] - y0
                u = (cx + (-fy * dx + fx * dy) * scale).astype(int)
                v = (cy - (-fx * dx + fy * dy) * scale).astype(int)
                inside = (u >= 0) & (u < size) & (v >= 0) & (v < size)
                for a, b in zip(u[inside], v[inside]):
                    panel.set_at((a, b), col)
        if len(drv.plan_pts) > 1:
            pygame.draw.lines(panel, (*color, 255), False, [px(*p) for p in drv.plan_pts], 2)
        for o in drv.seen:
            col = SENSOR_COLORS[sensor_status(drv, o)]
            (ox, oy, _), (ex, ey, _), oyaw = o["c"], o["ext"], o["yaw"]
            co, si = math.cos(oyaw), math.sin(oyaw)
            ex, ey = max(ex, 0.6 / scale), max(ey, 0.6 / scale)  # keep small props visible
            poly = [px(ox + sx * ex * co - sy * ey * si, oy + sx * ex * si + sy * ey * co)
                    for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            pygame.draw.polygon(panel, (*col, 255), poly)
            if math.hypot(*o["v"]) > 0.5:
                pygame.draw.line(panel, (*col, 255), px(ox, oy),
                                 px(ox + PREDICT_T * o["v"][0], oy + PREDICT_T * o["v"][1]), 1)
        hl, hw = drv.half_l * scale, drv.half_w * scale
        pygame.draw.rect(panel, (255, 255, 255, 255), pygame.Rect(cx - hw, cy - hl, 2 * hw, 2 * hl).inflate(2, 2))
        panel.blit(self.font.render(f"{len(drv.lidar.sensors)} LiDARs  view {r:.0f} m", True, (255, 255, 255)), (6, 4))
        for i, (name, col) in enumerate(SENSOR_COLORS.items()):
            panel.blit(self.font.render(name, True, col), (6, size - 22 * (4 - i)))
        self.display.blit(panel, (self.w - size - 8, self.h - size - 8))

    def close(self):
        if self.cam and self.cam.is_alive:
            self.cam.destroy()
        for cam in self.cams.values():
            if cam and cam.is_alive:
                cam.destroy()
        pygame.quit()


def main():
    ap = argparse.ArgumentParser(description="Town04 cinematic race and multi-camera recording")
    ap.add_argument("--map", choices=("Town04",), default="Town04", help="cinematic races always use Town04")
    ap.add_argument("--cars", default=None, help="comma separated vehicle blueprints, repeated across the grid")
    ap.add_argument("--race-mode", choices=("race", "comparison"), default="race",
                    help="race balances pace for close duels; comparison leaves each driver unconstrained")
    ap.add_argument("--close-finish", action="store_true", default=True, help="leader-only pack pacing and assisted final duel (default)")
    ap.add_argument("--audi-duel", default="", help="scripted storyline: S0,S1,S2,S3,SLOW,FAST[,CYBER] (metres, pace factors)"
                    " - the Audi loses pace in S0-S1 and is passed, then regains it in S2-S3 and passes back")
    ap.add_argument("--no-close-finish", action="store_false", dest="close_finish", help="use the less compact baseline pacing")
    ap.add_argument("--grid", choices=("paired", "single"), default="paired")
    ap.add_argument("--grid-row-gap", type=float, default=8.0, help="metres between paired starting rows")
    ap.add_argument("--drivers", default="pursuit",
                    help="comma separated strategies, repeated for all racers; use pursuit for a fair shared controller")
    ap.add_argument("--circuit", choices=("random", "flow", "scenic"), default="scenic",
                    help="scenic uses A* through fixed Town04 checkpoints; random uses random A* destinations; flow follows the road")
    ap.add_argument("--countdown", type=float, default=3.0, help="synchronized start countdown in simulated seconds")
    ap.add_argument("--runoff", type=float, default=600.0, help="road beyond the finish so cars cross at racing speed")
    ap.add_argument("--after-finish", type=float, default=5.0, help="continue filming briefly after all cars finish")
    ap.add_argument("--despawn-distance", type=float, default=60.0,
                    help="remove each finisher this many metres beyond the line, after at least 2 seconds")
    ap.add_argument("--cinematic", default=None, metavar="DIRECTORY", help="record a directed film plus each car without the debug HUD")
    ap.add_argument("--film-fps", type=int, default=20, choices=(10, 20))
    ap.add_argument("--film-width", type=int, default=1280)
    ap.add_argument("--film-height", type=int, default=720)
    ap.add_argument("--start", type=int, default=None, help="spawn point index of the start")
    ap.add_argument("--length", type=float, default=5000.0, help="minimum race length for random/flow circuits (m); scenic uses its fixed checkpoints")
    ap.add_argument("--racers", type=int, default=4, help="number of autonomous racing cars")
    ap.add_argument("--traffic", type=int, default=0)
    ap.add_argument("--obstacles", type=int, default=0, help="number of barricades on the route")
    ap.add_argument("--params", default=PARAMS_FILE, help="parameter JSON file (driver.Params)")
    ap.add_argument("--vtop", type=float, default=None)
    ap.add_argument("--alat", type=float, default=None)
    ap.add_argument("--speed", type=float, default=1.0, help="initial simulation speed factor")
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-time", type=float, default=900.0)
    ap.add_argument("--telemetry", default=RUNS_DIR, help="directory for the run telemetry")
    ap.add_argument("--no-telemetry", action="store_true", help="disable telemetry (T does nothing)")
    ap.add_argument("--stall-time", type=float, default=STALL_TIME,
                    help="end the race when a car stays in the same spot for this many simulated seconds (0 = never)")
    ap.add_argument("--record", action="store_true", help="record telemetry from the start (else press T)")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    w, h = (int(x) for x in args.res.split("x"))
    cars = args.cars.split(",") if args.cars else CARS
    driver_map = {"pursuit": Driver, "state": StateFeedbackDriver,
                  "nonlinear": NonlinearStateFeedbackDriver, "mpc": MPCDriver}
    try:
        selected_drivers = [driver_map[name.strip()] for name in args.drivers.split(",")]
    except KeyError as exc:
        ap.error("unknown driver %s; choose pursuit,state,nonlinear,mpc" % exc)
    if args.racers < 1 or args.length <= 0 or args.runoff < 200 or args.countdown < 0 or args.grid_row_gap < 8:
        ap.error("racers/length must be positive, runoff >= 200 m and countdown >= 0")
    params = Params.load(args.params) if os.path.exists(args.params) else Params()
    params.race_tactics = args.race_mode == "race"
    if args.vtop is not None:
        params.v_top = args.vtop
    if args.alat is not None:
        params.a_lat = args.alat
    t = 0.0
    print(f"Parameters: {args.params if os.path.exists(args.params) else 'defaults'}")

    client, world = connect(map_name=args.map, timeout=180.0)
    args.map = world.get_map().name.rsplit("/", 1)[-1]
    print(f"Map: {args.map}; circuit: {args.circuit}", flush=True)
    original_weather = world.get_weather()
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.no_rendering_mode = False
    settings.synchronous_mode, settings.fixed_delta_seconds = True, DT
    world.apply_settings(settings)
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)

    if args.cinematic:
        weather = world.get_weather()
        weather.sun_altitude_angle, weather.sun_azimuth_angle = 28.0, 225.0
        weather.cloudiness, weather.fog_density = 12.0, 0.0
        weather.precipitation = weather.precipitation_deposits = weather.wetness = 0.0
        world.set_weather(weather)
    spawns = world.get_map().get_spawn_points()
    if args.start is None and args.circuit == "scenic":
        args.start = 205
    a = spawns[args.start] if args.start is not None else rng.choice(spawns)
    racers, others, view, tel = [], [], None, None
    try:
        t_plan = time.time()
        slots = grid(world, a, args.racers + 4, layout=args.grid, row_gap=args.grid_row_gap)
        driver_classes = [selected_drivers[i % len(selected_drivers)] for i in range(args.racers)]
        racers += spawn_racers(world, args.racers, cars, slots, None, params, driver_classes,
                               stall_time=args.stall_time)
        # Plan from the rearmost car actually spawned, so every grid slot is on the route.
        back = rearmost([r.spawn for r in racers], a)
        scenic_finish = None
        if args.circuit == "scenic":
            from carla_race.cinematic import scenic_route
            route, scenic_finish = scenic_route(world, back.location, args.runoff)
        elif args.circuit == "flow":
            from carla_race.cinematic import flowing_route
            route = flowing_route(world, back.location, args.length + args.runoff)
        else:
            route = long_route(world, back.location, args.length + args.runoff, rng)
        path = plan(world, route, params)
        # A* route nodes as fed to the planner (for the A key)
        nodes = np.array([[wp.transform.location.x, wp.transform.location.y, wp.transform.location.z + 0.4]
                          for wp, _ in route])
        node_junc = np.array([wp.is_junction for wp, _ in route])
        if scenic_finish is not None:
            finish_i = int(np.argmin(np.hypot(path.xy[:, 0] - scenic_finish.x, path.xy[:, 1] - scenic_finish.y)))
            finish_s = float(path.s[finish_i])
        else:
            finish_s = min(args.length, path.s[-1] - 200.0)
        for r in racers:
            r.path, r.finish_s, r.drive_on = path, finish_s, True
            r.despawn_after = args.despawn_distance
        finish_line = FinishLine(world, path, finish_s)
        for r in racers:
            r.finish_line = finish_line
        print(f"Race: {finish_s:.0f} m + {path.s[-1] - finish_s:.0f} m runoff (planned in {time.time() - t_plan:.1f} s)")
        goal_i = int(np.searchsorted(path.s, finish_s))
        goal = carla.Location(path.xy[goal_i, 0], path.xy[goal_i, 1], path.z[goal_i])
        traffic = spawn_traffic(world, tm, args.traffic, [a.location, goal], rng)
        props = spawn_obstacles(world, path, args.obstacles, rng, args.max_time)
        others += traffic + props
        for _ in range(20):
            world.tick()
        if not args.no_telemetry:
            tel = Telemetry(args.telemetry, args, params, path, dt=DT)
            tel.meta["race_length"] = finish_s
            tel.add_props(props)
        for i, r in enumerate(racers):
            r.start(driver_classes[i])
            print(f"  {r.name} {r.car.type_id}: {r.drv.lim.summary()}")
            if tel:
                tel.add_racer(r)
        from carla_race.race_director import ChainPace as PackPace
        pack_pace = PackPace(racers, enabled=args.race_mode == "race", close_finish=args.close_finish)
        if args.audi_duel:
            v = [float(x) for x in args.audi_duel.split(",")]
            s0, s1, s2, s3, slow, fast = v[:6]
            pack_pace.scenario = (("audi.tt", s0, s1, slow), ("audi.tt", s2, s3, fast))
            if len(v) > 6:  # the car that passed also eases off a little afterwards
                pack_pace.scenario += (("cybertruck", s2, s3, v[6]),)
        truth = [(r.name, r.car) for r in racers] + [("traffic", c) for c in traffic]
        if tel and args.record:
            tel.start(0.0, racers)

        if args.cinematic:
            from carla_race.cinematic import film_race
            t = film_race(world, racers, args, tel, truth, DT)
            return

        # Hold every car until the same release tick; LiDARs warm up during the countdown.
        for _ in range(int(round(args.countdown / DT))):
            finish_line.draw()
            for r in racers:
                r.car.apply_control(carla.VehicleControl(brake=1.0))
            world.tick()

        fwd = a.get_forward_vector()
        world.get_spectator().set_transform(carla.Transform(
            a.location + carla.Location(x=-15 * fwd.x, y=-15 * fwd.y, z=45),
            carla.Rotation(pitch=-55, yaw=a.rotation.yaw)))
        
        view = View(world, w, h)
        sel, follow, paused, show_lines, world_lines, show_sensors = 0, False, False, True, False, True
        show_nodes = False
        grid_view = False
        racing_line = np.column_stack([path.xy, path.z + 0.15])
        speed_i = min(range(len(SPEEDS)), key=lambda i: abs(SPEEDS[i] - args.speed))
        
        view.attach(racers[sel].car)
        view.attach_all(racers)

        t, quit_ = 0.0, False
        while not quit_:
            wall = time.time()
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    quit_ = True
                elif ev.type == pygame.KEYDOWN:
                    k = ev.key
                    if k in (pygame.K_ESCAPE, pygame.K_q):
                        quit_ = True
                    elif k == pygame.K_c:
                        follow = not follow
                    elif k == pygame.K_t and tel:
                        tel.toggle(t, racers)
                    elif k == pygame.K_m and not racers[sel].done:
                        racers[sel].set_manual(racers[sel].manual is None)
                    elif k == pygame.K_r and racers[sel].manual is not None:
                        racers[sel].manual.reverse = not racers[sel].manual.reverse
                    elif k == pygame.K_TAB:
                        alive = [i for i, r in enumerate(racers) if not r.done]
                        if alive:
                            racers[sel].set_manual(False)
                            sel = next((i for i in alive if i > sel), alive[0])
                            view.attach(racers[sel].car)
                    elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        speed_i = min(speed_i + 1, len(SPEEDS) - 1)
                    elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        speed_i = max(speed_i - 1, 0)
                    elif k in (pygame.K_p, pygame.K_SPACE):
                        paused = not paused
                    elif k == pygame.K_l:
                        show_lines = not show_lines
                    elif k == pygame.K_k:
                        world_lines = not world_lines
                    elif k == pygame.K_s:
                        show_sensors = not show_sensors
                    elif k == pygame.K_a:
                        show_nodes = not show_nodes
                    elif k == pygame.K_v:
                        grid_view = not grid_view

            if not paused:
                crossing_now = any(r.t_finish is not None and 0 <= t - r.t_finish < 1.0 for r in racers)
                finish_line.draw(show_text=crossing_now)
                frame = world.tick()
                t += DT
                keys = pygame.key.get_pressed()
                pack_pace.update(DT)
                for i, r in enumerate(racers):
                    r.step(t, frame, keys if i == sel else None)
                if tel:
                    tel.step(t, frame, racers, world, truth)
            if racers[sel].done:  # selected car finished: switch to one still racing
                alive = [i for i, r in enumerate(racers) if not r.done]
                if alive:
                    sel = alive[0]
                    view.attach(racers[sel].car)
            cur = racers[sel]
            finish_shot = any(not r.done and 0 <= r.finish_s - path.s[r.drv.idx] < 110 for r in racers)
            finish_shot = finish_shot or any(r.t_finish is not None and t - r.t_finish < 4.5 for r in racers)
            if finish_shot:
                if not view.finish_view:
                    view.attach_finish(finish_line)
                world.get_spectator().set_transform(finish_line.camera_pose())
            elif view.finish_view and cur.car.is_alive:
                view.attach(cur.car)
            if args.race_mode == "race" and not finish_shot:
                from carla_race.race_director import closest_duel
                from carla_race.cinematic import duel_camera_pose, SHOT_SECONDS
                pair = closest_duel(racers)
                if pair:
                    _, first, second = pair
                    tf = duel_camera_pose(racers[first].car, racers[second].car, int(t / SHOT_SECONDS))
                    view.direct_race(tf)
                    world.get_spectator().set_transform(tf)
            elif follow and cur.car.is_alive and not finish_shot:
                chase_camera(world, cur.car.get_transform())

            sp = SPEEDS[speed_i]
            if grid_view:
                view.draw_grid(racers)
            else:
                overlays = []
                if show_lines:
                    i0 = cur.drv.idx
                    overlays.append((racing_line[i0:i0 + 250], LINE_GRAY, 1, PATH_ALPHA))
                    for r in racers:
                        if not r.done and len(r.drv.plan_pts) > 1:
                            overlays.append((plan_points(r), COLORS.get(r.name, (240, 240, 240)), 2, OVERLAY_ALPHA))
                if show_sensors:
                    overlays += sensor_overlays(cur.drv)
                points = []
                if show_nodes:
                    px, py = cur.drv.pose[:2]
                    near = np.hypot(nodes[:, 0] - px, nodes[:, 1] - py) < NODE_RADIUS
                    for junc, col in NODE_COLORS.items():
                        points.append((nodes[near & (node_junc == junc)], (*col, 255), 5))
                    if world_lines and not paused:
                        for p, junc in zip(nodes[near], node_junc[near]):
                            world.debug.draw_point(carla.Location(*map(float, p)), size=0.08,
                                                   color=carla.Color(*(int(c * WORLD_DIM) for c in NODE_COLORS[junc])),
                                                   life_time=1.5 * DT)
                if world_lines and not paused:
                    i0 = cur.drv.idx
                    draw_world_line(world, racing_line[i0:i0 + 200:8], (60, 60, 60), 0.02, 1.5 * DT)
                    for r in racers:
                        if not r.done and len(r.drv.plan_pts) > 1:
                            draw_world_line(world, plan_points(r, 6), COLORS.get(r.name, (240, 240, 240)),
                                            0.03, 1.5 * DT)

                d = cur.drv.dbg or dict(v=0.0, v_t=0.0, idx=cur.drv.idx)
                sp = SPEEDS[speed_i]
                mode = d.get("mode", "race")
                lines = [f"{cur.name} ({cur.car.type_id.split('.', 1)[1]})   [TAB switch]",
                         f"controller: {type(cur.drv).__name__}",
                         f"driving: {'MANUAL' + (' (R)' if cur.manual.reverse else '') if cur.manual else 'autonomous'}"
                         f"{'  reversing out' if mode == 'reverse' else ''}   [M]",
                         "telemetry: " + ("disabled" if tel is None else
                                          f"REC segment {tel.seg}   [T stop]" if tel.recording else
                                          f"off ({tel.seg} segments)   [T record]"),
                         f"t = {t:6.1f} s    sim speed x{'max' if sp == float('inf') else sp}"
                         f"{'  PAUSED' if paused else ''}",
                         f"v = {d['v'] * 3.6:5.0f} km/h  target {d['v_t'] * 3.6:5.0f} km/h",
                         f"progress {path.s[d['idx']]:5.0f} / {finish_s:.0f} m",
                         f"est. grip {d.get('a_lat', 0):4.1f} m/s2  slip {abs(d.get('beta', 0)) * 57.3:4.1f} deg",
                         f"CARLA camera: {'follow car' if follow else 'free'}   [C]",
                         f"trajectories: window {'on' if show_lines else 'off'} [L]  CARLA {'on' if world_lines else 'off'} [K]",
                         f"A* nodes: {'on' if show_nodes else 'off'} [A]",
                         f"sensors: {len(cur.drv.seen)} objects, {len(cur.drv.threats)} threats   "
                         f"[S {'on' if show_sensors else 'off'}]",
                         f"view mode: Grid View [V toggle]"]
                for r in sorted(racers, key=lambda r: -(r.drv.idx if r.t_finish is None else 1e9 - r.t_finish)):
                    st = (f"{r.t_finish:.1f} s" if r.t_finish is not None else
                          f"DNF (stuck) {path.s[r.drv.idx]:.0f} m" if r.dnf else f"{path.s[r.drv.idx]:.0f} m")
                    lines.append(f"  {r.name}: {r.drv.dbg.get('v', 0.0) * 3.6:3.0f} km/h | {st}  collisions {len(r.hits)}")
                if show_sensors:
                    view.draw(lines, overlays, (cur.drv, COLORS.get(cur.name, (240, 240, 240))),
                              [(cur.drv.lidar.hits, (255, 255, 255, 200))] + points)
                else:
                    view.draw(lines, overlays, points=points)

            finished = all(r.done for r in racers)
            last_finish = max((r.t_finish or 0.0) for r in racers)
            if (finished and t >= last_finish + args.after_finish) or t > args.max_time:
                break
            stuck = [r.name for r in racers if r.dnf]
            if stuck:
                print(f"{', '.join(stuck)} stuck in the same spot for {args.stall_time:.0f} s: race stopped")
                break
            if not paused and sp != float("inf"):
                time.sleep(max(0.0, DT / sp - (time.time() - wall)))

        print("Results:")
        for r in racers:
            res = f"FINISHED in {r.t_finish:.1f} s, avg {finish_s / r.t_finish * 3.6:.0f} km/h" \
                if r.t_finish else "STUCK (race stopped)" if r.dnf else "did not finish"
            print(f"  {r.name}: {res}, vmax {r.vmax * 3.6:.0f} km/h, collisions {len(r.hits)} {r.hits[:3]}")
    finally:
        t = max([t] + [r.drv.t for r in racers if r.drv is not None])
        out = tel.close(t, racers) if tel else None
        if out:
            print(f"Telemetry: {os.path.abspath(out)} ({tel.seg} segments)")
        if view:
            view.close()
        world.apply_settings(original_settings)
        world.set_weather(original_weather)
        tm.set_synchronous_mode(False)
        for r in racers:
            r.destroy()
        for x in others:
            if x.is_alive:
                x.destroy()


if __name__ == "__main__":
    main()
