"""Carrera autónoma: genera el coche, opcionalmente tráfico y obstáculos, y conduce hasta la meta."""
import argparse
import random
import time

import carla
from carla_race.connection import connect
from carla_race.driver import Driver
from carla_race.planner import plan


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


def spawn_obstacles(world, path, n, rng):
    """Props estáticos sobre la ruta (cajas), para probar la evasión."""
    bp = world.get_blueprint_library().filter("static.prop.streetbarrier")[0]
    props = []
    for i in rng.sample(range(60, len(path) - 60), n):
        wp = world.get_map().get_waypoint(carla.Location(path.xy[i, 0], path.xy[i, 1], 0))
        t = wp.transform
        t.location.z += 0.5
        p = world.try_spawn_actor(bp, t)
        if p:
            props.append(p)
    return props


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="Town04")
    ap.add_argument("--start", type=int, default=None, help="índice de spawn point de salida")
    ap.add_argument("--goal", type=int, default=None, help="índice de spawn point de meta")
    ap.add_argument("--traffic", type=int, default=0)
    ap.add_argument("--obstacles", type=int, default=0)
    ap.add_argument("--vtop", type=float, default=40.0)
    ap.add_argument("--alat", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-time", type=float, default=300.0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    client, world = connect(map_name=args.map, timeout=180.0)
    settings = world.get_settings()
    settings.synchronous_mode, settings.fixed_delta_seconds = True, 0.05
    world.apply_settings(settings)
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)

    spawns = world.get_map().get_spawn_points()
    a = spawns[args.start] if args.start is not None else rng.choice(spawns)
    b = spawns[args.goal] if args.goal is not None else rng.choice(spawns)
    actors = []
    try:
        path = plan(world, a.location, b.location, v_top=args.vtop, a_lat=args.alat)
        print(f"Ruta: {path.s[-1]:.0f} m")
        ego = world.spawn_actor(world.get_blueprint_library().find("vehicle.tesla.model3"), a)
        actors.append(ego)
        col = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"),
                                carla.Transform(), attach_to=ego)
        actors.append(col)
        hits = []
        col.listen(lambda e: hits.append((e.other_actor.type_id, e.frame)))
        actors += spawn_traffic(world, tm, args.traffic, [a.location, b.location], rng)
        actors += spawn_obstacles(world, path, args.obstacles, rng)
        for _ in range(20):
            world.tick()

        drv = Driver(world, ego, path)
        spec, t0 = world.get_spectator(), world.get_snapshot().timestamp.elapsed_seconds
        vmax, n = 0.0, 0
        while True:
            world.tick()
            t = world.get_snapshot().timestamp.elapsed_seconds - t0
            ctl, done = drv.step(0.05)
            ego.apply_control(ctl)
            et = ego.get_transform()
            spec.set_transform(carla.Transform(et.location + carla.Location(z=40), carla.Rotation(pitch=-90)))
            vmax = max(vmax, drv.dbg["v"])
            n += 1
            if n % 100 == 0:
                d = drv.dbg
                print(f"t={t:6.1f} s={path.s[d['idx']]:6.0f}/{path.s[-1]:.0f} v={d['v']*3.6:5.1f} "
                      f"vt={d['v_t']*3.6:5.1f} gap={d['gap']:6.1f} off={d['off']:+.1f} hits={len(hits)}")
            if done or t > args.max_time:
                break
        print(f"{'META' if done else 'TIEMPO AGOTADO'}: t={t:.1f} s, vmed={path.s[-1]/t*3.6:.1f} km/h, "
              f"vmax={vmax*3.6:.1f} km/h, colisiones={len(hits)} {hits[:3]}")
    finally:
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = False, None
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)
        for x in reversed(actors):
            if x.is_alive:
                x.destroy()


if __name__ == "__main__":
    main()
