"""Headless benchmark: runs the race without the pygame window, as fast as possible, and prints
times, top speed, collisions and how far each car left the road band.

  python3 scripts/bench.py --start 10 --length 3000 --racers 1 --obstacles 0
"""
import argparse
import json
import os
import random
import sys
import time

import carla
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from race import (  # noqa: E402
    CARS,
    DRIVER_CLASSES,
    DT,
    PARAMS_FILE,
    RUNS_DIR,
    STALL_TIME,
    grid,
    rearmost,
    spawn_obstacles,
    spawn_racers,
    spawn_traffic,
)

from carla_race.connection import connect  # noqa: E402
from carla_race.driver import Driver, MPCDriver, NonlinearStateFeedbackDriver, Params, StateFeedbackDriver  # noqa: E402
from carla_race.planner import Path, long_route, plan  # noqa: E402
from carla_race.telemetry import Telemetry  # noqa: E402


class Video:
    """Chase-camera recording of a car, encoded straight to mp4 with ffmpeg."""

    def __init__(self, path, world, car, w=640, h=360, fps=5.0):
        import subprocess
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
             "-preset", "veryfast", "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)
        bpl = world.get_blueprint_library()
        bp = bpl.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(w))
        bp.set_attribute("image_size_y", str(h))
        bp.set_attribute("fov", "88")
        bp.set_attribute("sensor_tick", str(1.0 / fps))
        tf = carla.Transform(carla.Location(x=-10.0, z=3.8), carla.Rotation(pitch=-7.0))
        self.cam = world.spawn_actor(bp, tf, attach_to=car,
                                     attachment_type=carla.AttachmentType.SpringArmGhost)
        self.cam.listen(self._on_image)

    def _on_image(self, image):
        try:
            self.proc.stdin.write(image.raw_data)  # BGRA, same layout as the sensor
        except (BrokenPipeError, ValueError):
            pass

    def close(self):
        if self.cam is not None and self.cam.is_alive:
            self.cam.stop()
            self.cam.destroy()
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="Town04")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--length", type=float, default=3000.0)
    ap.add_argument("--racers", type=int, default=1)
    ap.add_argument("--cars", default=None, help="comma separated blueprints (default: race.CARS)")
    ap.add_argument("--traffic", type=int, default=0)
    ap.add_argument("--obstacles", type=int, default=0)
    ap.add_argument("--params", default=PARAMS_FILE)
    ap.add_argument("--set", action="append", default=[], help="override a parameter: name=value")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-time", type=float, default=600.0)
    ap.add_argument("--stall-time", type=float, default=STALL_TIME,
                    help="end the run when a car stays in the same spot for this many simulated seconds (0 = never)")
    ap.add_argument("--dt", type=float, default=DT, help="simulation step in seconds (default 0.05)")
    ap.add_argument("--path", default=None, help="reuse a path.npz from a previous run (skips planning)")
    ap.add_argument("--path-limit", type=float, default=None, help="finish line at this many metres (short test)")
    ap.add_argument("--video", default=None, help="record the race to this mp4")
    ap.add_argument("--video-fps", type=float, default=5.0, help="camera frames per simulated second")
    ap.add_argument("--video-size", default="640x360", help="WxH of the recorded video")
    ap.add_argument("--driver", choices=("pursuit", "state", "nonlinear", "mpc", "mix"), default="pursuit",
                    help="lateral controller: pure pursuit, state feedback, nonlinear state feedback, MPC, "
                         "or mix (one per car, as race.py: race.DRIVER_CLASSES)")
    ap.add_argument("--json", default=None, help="append the result as a JSON line to this file")
    ap.add_argument("--telemetry", default=RUNS_DIR, help="directory for the run telemetry")
    ap.add_argument("--no-telemetry", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    params = Params.load(args.params) if os.path.exists(args.params) else Params()
    for kv in args.set:
        k, v = kv.split("=", 1)
        setattr(params, k, type(getattr(params, k))(float(v)) if not isinstance(getattr(params, k), tuple) else v)
    cars = args.cars.split(",") if args.cars else CARS

    client, world = connect(map_name=args.map, timeout=180.0)
    settings = world.get_settings()
    settings.synchronous_mode, settings.fixed_delta_seconds = True, args.dt
    settings.no_rendering_mode = True
    world.apply_settings(settings)
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)
    spawns = world.get_map().get_spawn_points()
    a = spawns[args.start] if args.start is not None else rng.choice(spawns)
    racers, others, tel, video, t = [], [], None, None, 0.0
    try:
        slots = grid(world, a, args.racers + 4)  # spares in case a slot is occupied
        if args.driver == "mix":
            classes = (DRIVER_CLASSES + [Driver] * args.racers)[:args.racers]
        else:
            classes = [{"pursuit": Driver, "state": StateFeedbackDriver,
                        "nonlinear": NonlinearStateFeedbackDriver, "mpc": MPCDriver}[args.driver]] * args.racers
        racers += spawn_racers(world, args.racers, cars, slots, None, params,
                               classes, dt=args.dt, stall_time=args.stall_time)
        if args.path:
            path = Path.from_npz(args.path)  # fast: reuse the route of a previous run
        else:
            # Plan from the rearmost car actually spawned, so every grid slot is on the route.
            back = rearmost([r.spawn for r in racers], a)
            route = long_route(world, back.location, args.length, rng)
            path = plan(world, route, params)
        if args.path_limit and path.s[-1] > args.path_limit:
            path = path.truncated(args.path_limit)
        for r in racers:
            r.path = path
        goal = carla.Location(path.xy[-1, 0], path.xy[-1, 1], 0)
        traffic = spawn_traffic(world, tm, args.traffic, [a.location, goal], rng)
        props = spawn_obstacles(world, path, args.obstacles, rng, 5.0)
        others += traffic + props
        for _ in range(20):
            world.tick()
        if not args.no_telemetry:
            tel = Telemetry(args.telemetry, args, params, path, dt=args.dt)
            tel.add_props(props)
        for r in racers:
            r.start()
            r.out_max, r.beta_max = 0.0, 0.0
            if tel:
                tel.add_racer(r)
        truth = [(r.name, r.car) for r in racers] + [("traffic", c) for c in traffic]
        if tel:
            tel.start(0.0, racers)  # headless: the whole run is one segment
        if args.video:
            vw, vh = (int(x) for x in args.video_size.lower().split("x"))
            video = Video(args.video, world, racers[-1].car, w=vw, h=vh, fps=args.video_fps)
        t, wall = 0.0, time.time()
        while t < args.max_time and not all(r.done for r in racers) and not any(r.dnf for r in racers):
            frame = world.tick()
            t += args.dt
            for r in racers:
                if not r.done:
                    r.step(t, frame)
                    d = r.drv.dbg
                    if d and r.drv.idx > 20:
                        r.out_max = max(r.out_max, d["out"])
                        r.beta_max = max(r.beta_max, abs(d["beta"]))
            if tel:
                tel.step(t, frame, racers, world, truth)
        stuck = [r.name for r in racers if r.dnf]
        if stuck:
            print(f"{', '.join(stuck)} stuck in the same spot for {args.stall_time:.0f} s: run stopped at t={t:.1f} s")
        res = []
        for r in racers:
            res.append(dict(name=r.name, car=cars[racers.index(r) % len(cars)], length=float(path.s[-1]),
                            t=r.t_finish, progress=float(path.s[r.drv.idx]), vmax=r.vmax * 3.6,
                            hits=len(r.hits), hit_types=sorted(set(r.hits))[:4], out_max=r.out_max,
                            beta_max=np.degrees(r.beta_max), a_lat=r.drv.a_lat, brk=r.drv.brake_decel))
            x = res[-1]
            print(f"{x['name']} {x['car']} [{type(r.drv).__name__}]: "
                  f"{'t=%.1f s' % x['t'] if x['t'] else 'DNF%s %.0f m' % (' (stuck)' if r.dnf else '', x['progress'])} / {x['length']:.0f} m, "
                  f"vmax {x['vmax']:.0f}, collisions {x['hits']} {x['hit_types']}, off-band {x['out_max']:.2f} m, "
                  f"beta {x['beta_max']:.1f} deg, a_lat {x['a_lat']:.1f}, braking {x['brk']:.1f}")
        print(f"(simulated in {time.time() - wall:.0f} s wall time)")
        if args.json:
            with open(args.json, "a") as f:
                f.write(json.dumps(dict(args=vars(args), res=res)) + "\n")
    finally:
        if video is not None:
            video.close()
        out = tel.close(t, racers) if tel else None
        if out:
            print(f"Telemetry: {os.path.abspath(out)}")
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = False, None
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)
        for r in racers:
            r.destroy()
        for x in others:
            if x.is_alive:
                x.destroy()


if __name__ == "__main__":
    main()
