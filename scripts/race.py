"""Autonomous race between several cars, with a pygame window to watch and control the simulation.

Keys (with focus on the pygame window, as in manual_control.py):
  C          CARLA spectator camera: free / follow the selected car
  TAB        select next car
  + / -      speed up / slow down the simulation (x0.1 ... x8, and "max")
  L          show / hide the trajectories (racing line and each car's live local plan)
  P, SPACE   pause
  ESC, Q     quit
"""
import argparse
import os
import random
import time

import carla
import numpy as np
import pygame
from carla_race.connection import connect
from carla_race.driver import Driver, Params
from carla_race.planner import long_route, plan

DT = 0.05
SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]
PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "params.json")
CARS = ["vehicle.tesla.model3", "vehicle.ford.mustang", "vehicle.audi.tt", "vehicle.mercedes.coupe_2020"]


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


def grid(world, start, n):
    """Starting grid: the first car at `start`, the rest in adjacent lanes or behind."""
    wp0 = world.get_map().get_waypoint(start.location)
    slots, row = [], wp0
    while len(slots) < n:
        lane = [row]
        for nxt in (row.get_left_lane(), row.get_right_lane()):
            if nxt and nxt.lane_type == carla.LaneType.Driving and nxt.lane_id * row.lane_id > 0:
                lane.append(nxt)
        slots += lane
        prev = row.previous(12.0)
        if not prev:
            break
        row = prev[0]
    out = []
    for wp in slots[:n]:
        t = wp.transform
        t.location.z += 0.5
        out.append(t)
    out[0] = carla.Transform(start.location + carla.Location(z=0.3), start.rotation)
    return out


COLORS = {"coche1": (220, 30, 30), "coche2": (30, 90, 230), "coche3": (230, 200, 20), "coche4": (40, 200, 60)}
LINE_GRAY = (170, 170, 170)
WORLD_DIM = 0.25     # debug lines in CARLA are emissive: scale colours down so they do not glare
OVERLAY_ALPHA = 140  # transparency of the trajectories drawn over the pygame camera image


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
    def __init__(self, world, name, bp_id, spawn, path, params):
        bpl = world.get_blueprint_library()
        bp = bpl.find(bp_id)
        if bp.has_attribute("color"):
            bp.set_attribute("color", rng_color(name))
        bp.set_attribute("role_name", name)
        self.name, self.car = name, world.spawn_actor(bp, spawn)
        self.col = world.spawn_actor(bpl.find("sensor.other.collision"), carla.Transform(), attach_to=self.car)
        self.hits = []
        self.col.listen(lambda e: self.hits.append(e.other_actor.type_id))
        self.path, self.world, self.params = path, world, params
        self.drv, self.t_finish, self.vmax = None, None, 0.0

    def start(self):
        self.drv = Driver(self.world, self.car, self.path, self.params)

    def step(self, t):
        if self.t_finish is not None:
            return
        ctl, done = self.drv.step(DT)
        self.car.apply_control(ctl)
        self.vmax = max(self.vmax, self.drv.dbg["v"])
        if done:  # after the finish line it leaves the track so it does not block the others
            self.t_finish = t
            self.destroy()

    def destroy(self):
        for a in (self.col, self.car):
            if a.is_alive:
                a.destroy()


class View:
    """Pygame window with a chase camera of the selected car and a HUD."""

    def __init__(self, world, w, h):
        pygame.init()
        pygame.font.init()
        self.world, self.w, self.h = world, w, h
        self.display = pygame.display.set_mode((w, h), pygame.HWSURFACE | pygame.DOUBLEBUF)
        pygame.display.set_caption("carla_race")
        self.font = pygame.font.Font(pygame.font.get_default_font(), 16)
        self.cam, self.frame = None, None  # frame = (surface, world->camera matrix)
        self.f = w / (2.0 * np.tan(np.radians(90.0) / 2.0))  # focal length for the default 90 deg fov

    def attach(self, car):
        if self.cam and self.cam.is_alive:
            self.cam.destroy()
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(self.w))
        bp.set_attribute("image_size_y", str(self.h))
        ext = car.bounding_box.extent
        tf = carla.Transform(carla.Location(x=-2.5 * ext.x, z=3.0 * ext.z), carla.Rotation(pitch=-8.0))
        self.cam = self.world.spawn_actor(bp, tf, attach_to=car, attachment_type=carla.AttachmentType.SpringArmGhost)
        self.cam.listen(self._on_image)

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

    def draw(self, lines, overlays=()):
        """HUD text plus 3D polylines `overlays` = [(points (N, 3), rgb, width), ...]."""
        frame = self.frame
        if frame is not None:
            self.display.blit(frame[0], (0, 0))
            layer = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
            for pts, color, width in overlays:
                if len(pts) > 1:
                    for run in self._project(frame[1], pts):
                        pygame.draw.lines(layer, (*color, OVERLAY_ALPHA), False, run, width)
            self.display.blit(layer, (0, 0))
        else:
            self.display.fill((0, 0, 0))
        box = pygame.Surface((330, 22 * len(lines) + 12))
        box.set_alpha(150)
        self.display.blit(box, (0, 0))
        for i, txt in enumerate(lines):
            self.display.blit(self.font.render(txt, True, (255, 255, 255)), (8, 6 + 22 * i))
        pygame.display.flip()

    def close(self):
        if self.cam and self.cam.is_alive:
            self.cam.destroy()
        pygame.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="Town04")
    ap.add_argument("--start", type=int, default=None, help="spawn point index of the start")
    ap.add_argument("--length", type=float, default=5000.0, help="minimum race length (m)")
    ap.add_argument("--racers", type=int, default=2, help="number of autonomous racing cars")
    ap.add_argument("--traffic", type=int, default=0)
    ap.add_argument("--obstacles", type=int, default=6, help="number of barricades on the route")
    ap.add_argument("--params", default=PARAMS_FILE, help="parameter JSON file (driver.Params)")
    ap.add_argument("--vtop", type=float, default=None)
    ap.add_argument("--alat", type=float, default=None)
    ap.add_argument("--speed", type=float, default=1.0, help="initial simulation speed factor")
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-time", type=float, default=900.0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    w, h = (int(x) for x in args.res.split("x"))
    params = Params.load(args.params) if os.path.exists(args.params) else Params()
    if args.vtop is not None:
        params.v_top = args.vtop
    if args.alat is not None:
        params.a_lat = args.alat
    print(f"Parámetros: {args.params if os.path.exists(args.params) else 'por defecto'}")

    client, world = connect(map_name=args.map, timeout=180.0)
    settings = world.get_settings()
    settings.synchronous_mode, settings.fixed_delta_seconds = True, DT
    world.apply_settings(settings)
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)

    spawns = world.get_map().get_spawn_points()
    a = spawns[args.start] if args.start is not None else rng.choice(spawns)
    racers, others, view = [], [], None
    try:
        t_plan = time.time()
        route = long_route(world, a.location, args.length, rng)
        path = plan(world, route, params)
        print(f"Ruta: {path.s[-1]:.0f} m (planificada en {time.time() - t_plan:.1f} s)")
        for i, tf in enumerate(grid(world, a, args.racers)):
            racers.append(Racer(world, f"coche{i + 1}", CARS[i % len(CARS)], tf, path, params))
        goal = carla.Location(path.xy[-1, 0], path.xy[-1, 1], 0)
        others += spawn_traffic(world, tm, args.traffic, [a.location, goal], rng)
        others += spawn_obstacles(world, path, args.obstacles, rng, args.max_time)
        for _ in range(20):
            world.tick()
        for r in racers:
            r.start()
            print(f"  {r.name} {r.car.type_id}: {r.drv.lim.summary()}")

        fwd = a.get_forward_vector()
        world.get_spectator().set_transform(carla.Transform(
            a.location + carla.Location(x=-15 * fwd.x, y=-15 * fwd.y, z=45),
            carla.Rotation(pitch=-55, yaw=a.rotation.yaw)))
        view = View(world, w, h)
        sel, follow, paused, show_lines = 0, False, False, True
        racing_line = np.column_stack([path.xy, path.z + 0.15])
        draw_world_line(world, racing_line[::5], LINE_GRAY, 0.04, args.max_time)
        speed_i = min(range(len(SPEEDS)), key=lambda i: abs(SPEEDS[i] - args.speed))
        view.attach(racers[sel].car)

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
                    elif k == pygame.K_TAB:
                        alive = [i for i, r in enumerate(racers) if r.t_finish is None]
                        if alive:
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

            if not paused:
                world.tick()
                t += DT
                for r in racers:
                    r.step(t)
            if racers[sel].t_finish is not None:  # selected car finished: switch to one still racing
                alive = [i for i, r in enumerate(racers) if r.t_finish is None]
                if alive:
                    sel = alive[0]
                    view.attach(racers[sel].car)
            cur = racers[sel]
            if follow and cur.car.is_alive:
                chase_camera(world, cur.car.get_transform())

            overlays = []
            if show_lines:
                i0 = cur.drv.idx
                overlays.append((racing_line[i0:i0 + 250], LINE_GRAY, 1))
                for r in racers:
                    if r.t_finish is None and len(r.drv.plan_pts) > 1:
                        pts = plan_points(r)
                        overlays.append((pts, COLORS.get(r.name, (240, 240, 240)), 3))
                        if not paused:  # server window: lines live two ticks, so changes are visible
                            draw_world_line(world, plan_points(r, 4), COLORS.get(r.name, (240, 240, 240)),
                                            0.06, 2 * DT)

            d = cur.drv.dbg or dict(v=0.0, v_t=0.0, idx=cur.drv.idx)
            sp = SPEEDS[speed_i]
            lines = [f"{cur.name} ({cur.car.type_id.split('.', 1)[1]})   [TAB cambia]",
                     f"t = {t:6.1f} s    simulación x{'máx' if sp == float('inf') else sp}"
                     f"{'  PAUSA' if paused else ''}",
                     f"v = {d['v'] * 3.6:5.0f} km/h   objetivo {d['v_t'] * 3.6:5.0f} km/h",
                     f"recorrido {path.s[d['idx']]:5.0f} / {path.s[-1]:.0f} m",
                     f"agarre est. {d.get('a_lat', 0):4.1f} m/s2  derrape {abs(d.get('beta', 0)) * 57.3:4.1f} deg",
                     f"cámara CARLA: {'sigue al coche' if follow else 'libre'}   [C]",
                     f"trazadas: {'sí' if show_lines else 'no'}   [L]"]
            for r in sorted(racers, key=lambda r: -(r.drv.idx if r.t_finish is None else 1e9 - r.t_finish)):
                st = f"META {r.t_finish:.1f} s" if r.t_finish is not None else f"{path.s[r.drv.idx]:.0f} m"
                lines.append(f"  {r.name}: {st}   choques {len(r.hits)}")
            view.draw(lines, overlays)

            if all(r.t_finish is not None for r in racers) or t > args.max_time:
                break
            if not paused and sp != float("inf"):
                time.sleep(max(0.0, DT / sp - (time.time() - wall)))

        print("Resultados:")
        for r in racers:
            res = f"META en {r.t_finish:.1f} s, vmed {path.s[-1] / r.t_finish * 3.6:.0f} km/h" \
                if r.t_finish else "sin terminar"
            print(f"  {r.name}: {res}, vmax {r.vmax * 3.6:.0f} km/h, choques {len(r.hits)} {r.hits[:3]}")
    finally:
        if view:
            view.close()
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = False, None
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)
        for r in racers:
            r.destroy()
        for x in others:
            if x.is_alive:
                x.destroy()


if __name__ == "__main__":
    main()
