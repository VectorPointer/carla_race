"""Conecta, carga un mapa, genera un coche y lo sigue con la cámara del espectador."""
import argparse
import random
import time

import carla
from carla_race.connection import connect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="Town04")
    ap.add_argument("--seconds", type=float, default=15.0)
    args = ap.parse_args()

    client, world = connect(map_name=args.map)
    bp = world.get_blueprint_library().find("vehicle.tesla.model3")
    spawn = random.choice(world.get_map().get_spawn_points())
    car = world.spawn_actor(bp, spawn)
    try:
        t_end = time.time() + args.seconds
        while time.time() < t_end:
            t = car.get_transform()
            world.get_spectator().set_transform(
                carla.Transform(t.location + carla.Location(z=30), carla.Rotation(pitch=-90))
            )
            time.sleep(0.05)
    finally:
        car.destroy()


if __name__ == "__main__":
    main()
