"""Photograph two staged racing scenes on the recorded Town04 circuit."""
import argparse
import json
import math
from pathlib import Path
import queue

import carla
import numpy as np

from carla_race.cinematic import look_at


def capture(output, path):
    client = carla.Client('localhost', 2000)
    client.set_timeout(180)
    world = client.get_world()
    if len(world.get_actors().filter('vehicle.*')):
        raise RuntimeError('Capture requires an empty scene; existing vehicles left untouched')
    if not world.get_map().name.endswith('Town04'):
        world = client.load_world('Town04')
    original_settings, original_weather = world.get_settings(), world.get_weather()
    route = np.load(str(path))
    output.mkdir(parents=True, exist_ok=True)
    actors, camera = [], None
    manifest = dict(map=world.get_map().name, route=str(path),
                    description='Staged racing photographs rendered in CARLA', images=[])

    def pose(distance, lateral=0):
        x = float(np.interp(distance, route['s'], route['xy'][:, 0]))
        y = float(np.interp(distance, route['s'], route['xy'][:, 1]))
        z = float(np.interp(distance, route['s'], route['z']))
        yaw = float(np.interp(distance, route['s'], route['yaw']))
        return carla.Transform(carla.Location(x=x - math.sin(yaw) * lateral,
                                             y=y + math.cos(yaw) * lateral, z=z + .4),
                               carla.Rotation(yaw=math.degrees(yaw)))

    scenes = [
        ('01_outer_curve.png', 650, [
            ('vehicle.kawasaki.ninja', 653, .2, None),
            ('vehicle.audi.tt', 650, 2.8, '210,20,15'),
            ('vehicle.mini.cooper_s_2021', 641, .5, '15,100,200'),
            ('vehicle.jeep.wrangler_rubicon', 632, 2.5, '235,180,20')]),
        ('02_highway_battle.png', 2755, [
            ('vehicle.yamaha.yzf', 2758, -1.1, None),
            ('vehicle.dodge.charger_police_2020', 2755, 1.6, None),
            ('vehicle.ford.mustang', 2746, -1.3, '240,160,0'),
            ('vehicle.audi.etron', 2737, 1.6, '15,90,180')]),
    ]
    try:
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = True, .05
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        weather = carla.WeatherParameters.ClearNoon
        weather.sun_altitude_angle, weather.sun_azimuth_angle = 28, 235
        world.set_weather(weather)
        library = world.get_blueprint_library()
        bp = library.find('sensor.camera.rgb')
        for key, value in [('image_size_x', '1920'), ('image_size_y', '1080'),
                           ('fov', '67'), ('sensor_tick', '0')]:
            bp.set_attribute(key, value)
        camera = world.spawn_actor(bp, carla.Transform(carla.Location(z=50)))
        frames = queue.Queue()
        camera.listen(frames.put)
        for filename, center_s, cast in scenes:
            for model, distance, lateral, color in cast:
                bp = library.find(model)
                bp.set_attribute('role_name', 'race_photo')
                if color and bp.has_attribute('color'):
                    bp.set_attribute('color', color)
                car = world.spawn_actor(bp, pose(distance, lateral))
                actors.append(car)
                car.apply_control(carla.VehicleControl(brake=1, hand_brake=True))
                if 'police' in model:
                    car.set_light_state(carla.VehicleLightState(
                        carla.VehicleLightState.Special1 | carla.VehicleLightState.Special2))
            for _ in range(40):
                world.tick()
            for car in actors:
                car.set_simulate_physics(False)
            anchor = pose(center_s)
            target = anchor.location - anchor.get_forward_vector() * 4 + carla.Location(z=.5)
            eye = target + anchor.get_forward_vector() * 21 - anchor.get_right_vector() * 13 + carla.Location(z=5)
            view = look_at(eye, target)
            camera.set_transform(view)
            world.get_spectator().set_transform(view)
            for _ in range(12):
                wanted = world.tick()
            while True:
                frame = frames.get(timeout=20)
                if frame.frame == wanted:
                    frame.save_to_disk(str(output / filename))
                    break
            manifest['images'].append(dict(file=filename, models=[item[0] for item in cast],
                                           circuit_distance=center_s))
            print('Saved ' + str(output / filename), flush=True)
            for car in actors:
                car.destroy()
            actors = []
            world.tick()
        (output / 'scenes.json').write_text(json.dumps(manifest, indent=2))
    finally:
        if camera is not None:
            try:
                camera.stop()
            except RuntimeError:
                pass
            try:
                camera.destroy()
            except RuntimeError:
                pass
        for actor in actors:
            try:
                actor.destroy()
            except RuntimeError:
                pass
        world.tick()
        world.set_weather(original_weather)
        world.apply_settings(original_settings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('out/cinematic/circuit_photos'))
    parser.add_argument('--path', type=Path,
                        default=Path('runs/20261021-140203_Town04_seed1/path.npz'))
    args = parser.parse_args()
    capture(args.output, args.path)
