"""Render real CARLA vehicle casting photographs; no performance claims are made."""
import argparse
import json
import math
from pathlib import Path
import queue
import random

import carla

from race_cinematic import grid
from carla_race.cinematic import look_at


def capture(output, seed=41, count=16):
    client = carla.Client('localhost', 2000)
    client.set_timeout(20)
    world = client.get_world()
    settings, weather = world.get_settings(), world.get_weather()
    if len(world.get_actors().filter('vehicle.*')):
        raise RuntimeError('Casting needs an empty scene; existing vehicles were left untouched')
    rng = random.Random(seed)
    library = world.get_blueprint_library()
    candidates = sorted(b.id for b in library.filter('vehicle.*')
                        if int(b.get_attribute('number_of_wheels')) >= 4)
    featured = ['vehicle.tesla.model3', 'vehicle.dodge.charger_police_2020',
                'vehicle.tesla.cybertruck', 'vehicle.ford.mustang']
    selected = rng.sample([b for b in candidates if b not in featured], max(0, count - len(featured))) + featured
    output.mkdir(parents=True, exist_ok=True)
    config = world.get_settings()
    config.synchronous_mode, config.fixed_delta_seconds, config.no_rendering_mode = True, .05, False
    actors, camera = [], None
    result = dict(seed=seed, map=world.get_map().name, type='actual static vehicle casting',
                  performance_test=False, models=selected, images=[])
    try:
        world.apply_settings(config)
        scene = carla.WeatherParameters.ClearNoon
        scene.sun_altitude_angle, scene.sun_azimuth_angle = 26, 235
        world.set_weather(scene)
        blueprint = library.find('sensor.camera.rgb')
        for key, value in [('image_size_x', '1600'), ('image_size_y', '900'), ('fov', '70'), ('sensor_tick', '0')]:
            blueprint.set_attribute(key, value)
        camera = world.spawn_actor(blueprint, carla.Transform(carla.Location(z=25)))
        frames = queue.Queue()
        camera.listen(frames.put)
        spawns = world.get_map().get_spawn_points()
        if world.get_map().name.endswith('Town04'):
            anchor = spawns[205]
        else:
            choices = []
            for candidate in spawns:
                wp = world.get_map().get_waypoint(candidate.location)
                neighbors = [lane for lane in (wp.get_left_lane(), wp.get_right_lane())
                             if lane and lane.lane_type == carla.LaneType.Driving and lane.lane_id * wp.lane_id > 0]
                back, ahead = wp.previous(35), wp.next(35)
                straight = back and ahead and all(abs((p.transform.rotation.yaw - wp.transform.rotation.yaw + 180) % 360 - 180) < 8
                                                 for p in (back[0], ahead[0]))
                if neighbors and straight and not wp.is_junction:
                    choices.append(candidate)
            anchor = choices[0] if choices else spawns[0]
        slots = grid(world, anchor, 4, layout='paired')
        forward = anchor.get_forward_vector()
        right = anchor.get_right_vector()
        def photograph(filename, transform, models):
            camera.set_transform(transform)
            world.get_spectator().set_transform(transform)
            for _ in range(7):
                wanted = world.tick()
            while True:
                frame = frames.get(timeout=15)
                if frame.frame == wanted:
                    frame.save_to_disk(str(output / filename))
                    break
            result['images'].append(dict(file=filename, models=models))
        for group in range(0, len(selected), 4):
            models = selected[group:group + 4]
            for index, model in enumerate(models):
                bp = library.find(model)
                bp.set_attribute('role_name', 'visual_casting')
                if bp.has_attribute('color') and 'police' not in model and 'cybertruck' not in model:
                    colors = bp.get_attribute('color').recommended_values
                    if colors:
                        bp.set_attribute('color', rng.choice(colors))
                transform = slots[index]
                car = world.try_spawn_actor(bp, transform)
                if car is None:
                    raise RuntimeError('Cannot place casting vehicle: ' + model)
                actors.append(car)
                car.apply_control(carla.VehicleControl(brake=1, hand_brake=True))
                if 'police' in model:
                    car.set_light_state(carla.VehicleLightState(carla.VehicleLightState.Special1 | carla.VehicleLightState.Special2))
            # Let suspensions and wheels settle on the actual road before freezing.
            for _ in range(50):
                world.tick()
            for car in actors:
                car.set_simulate_physics(False)
            center = anchor.location - forward * 5 + right * 1.7 + carla.Location(z=.8)
            poses = [look_at(center + forward * 20 - right * 13 + carla.Location(z=10), center),
                     look_at(center - forward * 20 + right * 11 + carla.Location(z=5), center),
                     look_at(center + right * 10 + carla.Location(z=28), center)]
            for view, pose in zip(('front', 'rear', 'overview'), poses):
                photograph('casting_%02d_%s.png' % (group // 4 + 1, view), pose, models)
            parked = [car.get_transform() for car in actors]
            for index, car in enumerate(actors):
                # Individual portraits: move our other static props out of view.
                for j, other in enumerate(actors):
                    if j != index:
                        other.set_transform(carla.Transform(carla.Location(z=-200)))
                tr = parked[index]
                target = tr.location + carla.Location(z=.8)
                eye = target + tr.get_forward_vector() * 8 - tr.get_right_vector() * 5 + carla.Location(z=2.8)
                photograph('vehicle_%02d.png' % (group + index + 1), look_at(eye, target), [models[index]])
                for other, pose in zip(actors, parked):
                    other.set_transform(pose)
            for car in actors:
                car.destroy()
            actors = []
        (output / 'casting.json').write_text(json.dumps(result, indent=2))
        print('Rendered %d genuine photographs of %d models in %s' % (len(result['images']), len(selected), output))
    finally:
        # A freshly spawned actor can have is_alive=False until the first tick.
        # Destroy our handles unconditionally, including initialization failures.
        if camera is not None:
            try:
                camera.stop()
                camera.destroy()
            except RuntimeError:
                pass
        for car in actors:
            try:
                car.destroy()
            except RuntimeError:
                pass
        try:
            world.tick()
        except RuntimeError:
            pass
        world.set_weather(weather)
        world.apply_settings(settings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('out/cinematic/vehicle_casting'))
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--count', type=int, default=16)
    args = parser.parse_args()
    capture(args.output, args.seed, args.count)
