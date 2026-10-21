"""Synchronous, HUD-free multi-camera filming for scripts/race_cinematic.py.

Camera truth is used only by the film director. Drivers keep their LiDAR perception.
Frames are taken from CARLA RGB sensors, never from desktop screen capture.
"""
import json
import math
import os
import queue
import subprocess
import time

import carla
import numpy as np

SHOT_SECONDS = 240.0 / 154.0 * 2  # eight beats, for the edit's approximate 154 BPM soundtrack
SHOTS = ("aerial", "chase", "front", "side", "hood", "orbit", "chase", "aerial")


def flowing_route(world, start, length, step=2.0):
    """Follow connected lanes, preferring the smooth continuation through junctions."""
    from agents.navigation.local_planner import RoadOption
    wp = world.get_map().get_waypoint(start)
    route, distance = [], 0.0
    while distance < length:
        route.append((wp, RoadOption.LANEFOLLOW))
        successors = wp.next(step)
        if not successors:
            raise RuntimeError("The flowing circuit ends before the requested distance")
        yaw = wp.transform.rotation.yaw
        wp = min(successors, key=lambda p: abs((p.transform.rotation.yaw - yaw + 180) % 360 - 180))
        distance += step
    return route



SCENIC_CHECKPOINTS = (162, 167, 192, 300, 135)


def scenic_route(world, start, runoff):
    """A* through fixed Town04 checkpoints: outer S, town, bridge and tight ramps.

    Ordered checkpoints constrain A* to the intended circuit instead of allowing
    a single start-to-finish search to shortcut the scenic sections. The road
    after the finish is a connected drive-on extension, outside the timed race.
    """
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    if not world.get_map().name.endswith("Town04"):
        raise RuntimeError("The cinematic scenic circuit requires Town04")
    points = world.get_map().get_spawn_points()
    planner = GlobalRoutePlanner(world.get_map(), 2.0)
    route, current = [], start
    outside = world.get_map().get_waypoint(carla.Location(x=-250.0, y=-140.0)).transform.location
    checkpoints = [("outer S bends", outside)] + [(str(i), points[i].location) for i in SCENIC_CHECKPOINTS]
    for name, target in checkpoints:
        leg = planner.trace_route(current, target)
        if len(leg) < 2:
            raise RuntimeError("No route to scenic checkpoint " + name)
        route.extend(leg if not route else leg[1:])
        current = leg[-1][0].transform.location
    finish = current
    route.extend(flowing_route(world, finish, runoff)[1:])
    return route, finish

def look_at(eye, target):
    d = target - eye
    return carla.Transform(eye, carla.Rotation(
        pitch=math.degrees(math.atan2(d.z, math.hypot(d.x, d.y))),
        yaw=math.degrees(math.atan2(d.y, d.x))))


def relative_pose(parent, pose):
    """Convert a world camera pose into the rigid vehicle mount's local frame."""
    matrix = np.asarray(parent.get_inverse_matrix()) @ np.asarray(pose.get_matrix())
    pitch = math.asin(float(np.clip(matrix[2, 0], -1, 1)))
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    roll = math.atan2(-matrix[2, 1], matrix[2, 2])
    return carla.Transform(carla.Location(*map(float, matrix[:3, 3])),
                           carla.Rotation(pitch=math.degrees(pitch), yaw=math.degrees(yaw),
                                          roll=math.degrees(roll)))


def grid_camera_pose(racers, phase=0):
    positions = [r.car.get_location() for r in racers]
    center = carla.Location(x=sum(p.x for p in positions) / len(positions),
                            y=sum(p.y for p in positions) / len(positions),
                            z=sum(p.z for p in positions) / len(positions))
    forward = racers[0].car.get_transform().get_forward_vector()
    right = carla.Location(x=-forward.y, y=forward.x)
    return look_at(center + forward * (27 - 2 * phase) - right * 17 + carla.Location(z=15),
                   center + carla.Location(z=.6))


def camera_pose(car, shot, phase, overview=False, urban=False):
    tr = car.get_transform()
    yaw = math.radians(tr.rotation.yaw)
    f = np.array([math.cos(yaw), math.sin(yaw)])
    r = np.array([-f[1], f[0]])
    # Camera movement is continuous inside a shot; changes of shot are deliberate cuts.
    if shot == "aerial":
        back, side, up = -12.0, 12.0 + 4.0 * phase, 23.0 if overview else 17.0
    elif shot == "front":
        back, side, up = 10.0 + 2.0 * phase, -3.5, 2.0
    elif shot == "side":
        back, side, up = 1.0 - 4.0 * phase, 6.0, 2.7
    elif shot == "hood":
        # Chase just above the roof: the body and road remain visible, unlike a bumper view.
        back, side, up = -max(3.8, car.bounding_box.extent.x + 1.2), 0.0, max(2.5, 2 * car.bounding_box.extent.z + .9)
    elif shot == "orbit":
        angle = math.radians(-135.0 + 80.0 * phase)
        back, side, up = 9.0 * math.cos(angle), 9.0 * math.sin(angle), 5.0
    else:
        back, side, up = -9.0 - phase, -2.0, 3.8
    if urban:
        # Stay within the street canyon instead of placing side cameras inside buildings.
        if shot in ("side", "orbit"):
            back, side, up = -5.0 + 3.0 * phase, 2.6, 4.2
        elif shot == "aerial":
            back, side, up = -10.0, 5.0, 32.0
        elif shot == "front":
            back, side, up = 7.0, -1.0, 2.2
    xy = back * f + side * r
    eye = tr.location + carla.Location(x=float(xy[0]), y=float(xy[1]), z=up)
    # Look at the body for front/orbit shots, a few metres ahead for chase shots.
    ahead = 4.0 if shot in ("hood", "chase", "aerial") else 0.0
    target = tr.location + carla.Location(x=float(ahead * f[0]), y=float(ahead * f[1]), z=0.8)
    return look_at(eye, target)


def duel_camera_pose(first, second, shot_index, curvy=False):
    """Compose both rivals in one frame instead of photographing an isolated car."""
    a, b = first.get_transform(), second.get_transform()
    center = carla.Location(x=(a.location.x + b.location.x) / 2,
                            y=(a.location.y + b.location.y) / 2,
                            z=(a.location.z + b.location.z) / 2)
    f = a.get_forward_vector()
    right = carla.Location(x=-f.y, y=f.x)
    gap = a.location.distance(b.location)
    urban = 100 < center.x < 375 and -340 < center.y < -90
    mode = shot_index % 4
    if curvy:
        # Low straight-line offsets can cut through the trees inside a bend.
        # Look down on both cars here; keep the low views for straight battles.
        eye = center - f * 5 + right * 3 + carla.Location(z=max(27.,1.15*(gap+8)))
    elif mode == 0:
        eye = center - f * (12 + .6 * gap) + right * 3 + carla.Location(z=5)
    elif mode == 1:
        eye = center + f * (11 + .65 * gap) - right * 2 + carla.Location(z=3.5)
    elif mode == 2:
        eye = center - f * 6 + right * (3 if urban else 10) + carla.Location(z=27 if urban else 19)
    else:
        eye = center + right * (3 if urban else max(12, gap * .9)) + carla.Location(z=25 if urban else 10)
    return look_at(eye, center + carla.Location(z=.8))


class FilmCamera:
    def __init__(self, world, filename, width, height, fps, parent=None, spawn_sensor=True):
        self.filename, self.width, self.height = filename, width, height
        self.images = queue.Queue()
        self.sensor, self.encoder = None, None
        self.log = open(filename + ".ffmpeg.log", "w")
        try:
            bp = world.get_blueprint_library().find("sensor.camera.rgb")
            for name, value in (("image_size_x", width), ("image_size_y", height), ("fov", 78),
                                ("sensor_tick", 0.0), ("motion_blur_intensity", 0.12),
                                ("motion_blur_max_distortion", 0.12), ("gamma", 2.2)):
                if bp.has_attribute(name):
                    bp.set_attribute(name, str(value))
            if spawn_sensor:
                kwargs = dict(attach_to=parent, attachment_type=carla.AttachmentType.Rigid) if parent else {}
                self.sensor = world.spawn_actor(bp, carla.Transform(carla.Location(z=30)), **kwargs)
                self.sensor.listen(self.images.put)
            self.encoder = subprocess.Popen([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                "-pixel_format", "bgra", "-video_size", "%dx%d" % (width, height),
                "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "19", "-threads", "2",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", filename,
            ], stdin=subprocess.PIPE, stderr=self.log)
        except Exception:
            self.close()
            raise

    def frame(self, frame_id, write=True):
        deadline = time.monotonic() + 15.0
        while True:
            try:
                img = self.images.get(timeout=max(deadline - time.monotonic(), 0.01))
            except queue.Empty:
                raise RuntimeError("RGB camera timed out for frame %d: %s" % (frame_id, self.filename))
            if img.frame < frame_id:
                continue
            if img.frame != frame_id:
                raise RuntimeError("Unsynchronized camera frame: %d != %d" % (img.frame, frame_id))
            if write:
                self.write_image(img)
            return img

    def write_image(self, image):
        self.encoder.stdin.write(image.raw_data)

    def close(self):
        if self.sensor is not None and self.sensor.is_alive:
            self.sensor.stop()
            self.sensor.destroy()
        if self.encoder is not None:
            self.encoder.stdin.close()
            result = self.encoder.wait(timeout=60)
            self.encoder = None
            if result:
                self.log.close()
                raise RuntimeError("ffmpeg failed for " + self.filename)
        self.log.close()


class Director:
    def __init__(self, world, racers, args):
        self.world, self.racers, self.args = world, racers, args
        self.duel = None
        self.duel_pair = None
        self.duel_shot = None
        self.cameras, self.rows = [], []
        self.shot = None
        self.target = 0
        self.finish_mode = False
        self.focus_names, self.focus_until = [], -1.0
        from carla_race.finish import FinishLine
        self.finish = FinishLine(world, racers[0].path, racers[0].finish_s)
        os.makedirs(args.cinematic, exist_ok=True)
        try:
            self.cameras.append(FilmCamera(world, os.path.join(args.cinematic, "director_raw.mp4"),
                                           args.film_width, args.film_height, args.film_fps, spawn_sensor=False))
            for r in racers:
                self.cameras.append(FilmCamera(world, os.path.join(args.cinematic, r.name + "_raw.mp4"),
                                               args.film_width, args.film_height, args.film_fps, parent=r.car))
            self.cameras.append(FilmCamera(world, os.path.join(args.cinematic, 'finish_raw.mp4'),
                                           args.film_width, args.film_height, args.film_fps))
            self.cameras[-1].sensor.set_transform(self.finish.photo_camera_pose())
            self.director_source = len(self.cameras) - 1
            self.grid_view = True
        except Exception:
            self.close()
            raise

    def focus_event(self, event, film_t):
        self.focus_names = event["cars"]
        self.focus_until = film_t + 3.0

    def prepare(self, film_t):
        self.finish.draw()
        if film_t < self.args.countdown:
            tf = grid_camera_pose(self.racers, film_t / max(self.args.countdown, .05))
            self.cameras[-1].sensor.set_transform(tf)
            self.director_source = len(self.cameras) - 1
            for i, racer in enumerate(self.racers):
                self.cameras[i + 1].sensor.set_transform(relative_pose(racer.car.get_transform(), camera_pose(racer.car, 'front', 0)))
            return
        if self.grid_view:
            self.cameras[-1].sensor.set_transform(self.finish.photo_camera_pose())
            self.grid_view = False
        n = int(film_t / SHOT_SECONDS)
        phase = film_t / SHOT_SECONDS - n
        shot = SHOTS[n % len(SHOTS)]
        alive = [i for i, r in enumerate(self.racers) if r.car.is_alive and not r.done]
        if not alive:
            alive = [i for i, r in enumerate(self.racers) if r.car.is_alive]
        if not alive:
            self.director_source = len(self.cameras) - 1
            return
        if n != self.shot:
            self.shot = n
            # Alternate the leader, the tightest pair, and each car's hero shot.
            ordered = sorted(alive, key=lambda i: self.racers[i].drv.idx, reverse=True)
            if n % 3 == 0:
                self.target = ordered[0]
            elif n % 3 == 1 and len(ordered) > 1:
                self.target = min(ordered[1:], key=lambda i: min(
                    abs(self.racers[i].drv.idx - self.racers[j].drv.idx) for j in ordered if i != j))
            else:
                self.target = alive[(n // 3) % len(alive)]
            self.rows.append(dict(t=round(film_t, 3), shot=shot, car=self.racers[self.target].name))
        if not self.racers[self.target].car.is_alive:
            self.target = alive[0]
        loc = self.racers[self.target].car.get_location()
        urban = 100 < loc.x < 375 and -340 < loc.y < -90
        tf = camera_pose(self.racers[self.target].car, shot, phase, overview=True, urban=urban)
        host = self.target
        self.duel = None
        if getattr(self.args, "race_mode", "comparison") == "race" and len(alive) > 1:
            from carla_race.race_director import closest_duel
            pair = None
            focus = [i for i in alive if self.racers[i].name in getattr(self, "focus_names", [])]
            if film_t < getattr(self, "focus_until", -1) and len(focus) >= 2:
                first, second = focus[:2]
                gap = self.racers[first].car.get_location().distance(self.racers[second].car.get_location())
                if gap < 60:
                    pair = gap, first, second
            cached = getattr(self, "duel_pair", None)
            if pair is None and getattr(self, "duel_shot", None) == n and cached:
                first, second = cached
                if first in alive and second in alive:
                    gap = self.racers[first].car.get_location().distance(self.racers[second].car.get_location())
                    if gap < 42:
                        pair = gap, first, second
            if pair is None:
                pair = closest_duel(self.racers)
                self.duel_pair = pair[1:] if pair else None
                self.duel_shot = n
            if pair:
                gap, first, second = pair
                curvy = max(abs(self.racers[i].path.kappa[self.racers[i].drv.idx]) for i in (first, second)) > .008
                tf = duel_camera_pose(self.racers[first].car, self.racers[second].car, n, curvy=curvy)
                host = first
                self.duel = dict(cars=[self.racers[first].name, self.racers[second].name], gap=round(gap, 2))
        approaching = [r for r in self.racers if r.car.is_alive and r.t_finish is None
                       and 0 <= r.finish_s - r.path.s[r.drv.idx] < 110]
        recent = [r for r in self.racers if r.t_finish is not None
                  and -.06 <= film_t - self.args.countdown - r.t_finish < 4.5]
        at_finish = bool(approaching or recent)
        # Follow the leading pair toward the gate before switching to the line.
        contenders = sorted([r for r in self.racers if r.car.is_alive and r.t_finish is None],
                            key=lambda r: r.path.s[r.drv.idx], reverse=True)
        finish_tracking = False
        if getattr(self.args, 'close_finish', False) and len(contenders) >= 2 and not recent:
            first, second = contenders[:2]
            remaining = first.finish_s - first.path.s[first.drv.idx]
            gap = first.car.get_location().distance(second.car.get_location())
            if 12 < remaining < 150 and gap < 60:
                a, b = first.car.get_location(), second.car.get_location()
                center = carla.Location(x=(a.x+b.x)/2, y=(a.y+b.y)/2, z=(a.z+b.z)/2)
                forward = first.car.get_transform().get_forward_vector()
                right = carla.Location(x=-forward.y,y=forward.x)
                eye = center - forward * 24 + right * 8 + carla.Location(z=8)
                blend = min(.35, 12 / max(center.distance(self.finish.center),1))
                target = center * (1-blend) + self.finish.center * blend + carla.Location(z=1)
                tf = look_at(eye, target)
                host = self.racers.index(first)
                finish_tracking, at_finish = True, False
                self.duel = dict(cars=[first.name, second.name], gap=round(gap, 2))
        if at_finish:
            self.duel = None
            tf = self.finish.camera_pose()
            if not self.finish_mode:
                self.rows.append(dict(t=round(film_t, 3), shot="finish", car=self.racers[self.target].name))
        elif self.finish_mode:
            self.rows.append(dict(t=round(film_t, 3), shot=shot, car=self.racers[self.target].name))
        self.finish_mode = at_finish
        if finish_tracking and (not self.rows or self.rows[-1]['shot'] != 'finish_tracking'):
            self.rows.append(dict(t=round(film_t,3), shot='finish_tracking', car=contenders[0].name))
        self.director_source = len(self.cameras) - 1 if at_finish else host + 1
        for i, r in enumerate(self.racers):
            if r.car.is_alive:
                own_shot = SHOTS[(n + i * 2) % len(SHOTS)]
                loc = r.car.get_location()
                own_urban = 100 < loc.x < 375 and -340 < loc.y < -90
                pose = tf if i == host and not at_finish else camera_pose(r.car, own_shot, phase, urban=own_urban)
                self.cameras[i + 1].sensor.set_transform(relative_pose(r.car.get_transform(), pose))

    def capture(self, frame_id, write=True):
        for i, cam in enumerate(self.cameras[1:], 1):
            # Vehicle destruction also destroys its attached camera. Its raw
            # stream ends there; never wait for images from a despawned actor.
            if cam.sensor is None or not cam.sensor.is_alive:
                continue
            image = cam.frame(frame_id, write)
            if i == self.director_source:
                if write:
                    self.cameras[0].write_image(image)
                # Update the viewport after physics and sensor capture, rather
                # than moving its world camera ahead of the next physics step.
                self.world.get_spectator().set_transform(image.transform)

    def close(self):
        errors = []
        for cam in self.cameras:
            try:
                cam.close()
            except Exception as exc:
                errors.append(str(exc))
        self.cameras = []
        if errors:
            raise RuntimeError("; ".join(errors))


def film_race(world, racers, args, telemetry, truth, dt):
    """Use the same Racer/Driver pipeline as the interactive race, with synchronized RGB output."""
    director = Director(world, racers, args)
    steps = 0
    race_t = 0.0
    sample_every = int(round(1.0 / (args.film_fps * dt)))
    launched = False
    from carla_race.race_director import ChainPace as PackPace
    pack_pace = PackPace(racers, enabled=getattr(args, "race_mode", "comparison") == "race",
                         close_finish=getattr(args, 'close_finish', False))
    if getattr(args, 'audi_duel', ''):
        v = [float(x) for x in args.audi_duel.split(",")]
        s0, s1, s2, s3, slow, fast = v[:6]
        pack_pace.scenario = (("audi.tt", s0, s1, slow), ("audi.tt", s2, s3, fast))
        if len(v) > 6:  # the car that passed also eases off a little afterwards
            pack_pace.scenario += (("cybertruck", s2, s3, v[6]),)
    wall_start = time.monotonic()
    summary = dict(map=args.map, args=vars(args), race_length=racers[0].finish_s,
                   cars=[], shots=[], samples=[], speed_samples=[], camera_samples=[], events=[])
    summary['capture'] = dict(mount='rigid', rgb_sensors=len(racers)+1,
                              director='Selected rigid sensor frame; no separate free camera',
                              fixed_delta_seconds=dt)
    from carla_race.race_moments import RaceMoments
    moments = RaceMoments()
    summary["events"] = moments.events
    seen_contacts = {r.name: 0 for r in racers}
    clock_origin = None
    try:
        # Prime GPU cameras while all cars remain stationary.
        for _ in range(3):
            director.prepare(0.0)
            frame = world.tick()
            director.capture(frame, write=False)
        clock_origin = world.get_snapshot().timestamp.elapsed_seconds
        while race_t < args.max_time:
            film_t = steps * dt
            green = film_t >= args.countdown
            if green:
                if not launched:
                    print("GREEN: all cars released together", flush=True)
                    launched = True
                race_t += dt
                pack_pace.update(dt)
                for r in racers:
                    r.step(race_t, frame)
                states = {r.name: dict(s=float(r.path.s[r.drv.idx]), x=r.drv.pose[0], y=r.drv.pose[1],
                                      z=r.drv.pose[2], yaw=r.drv.pose[3], v=r.drv.dbg.get("v", 0),
                                      gap=r.drv.dbg.get("gap", math.inf),
                                      v_ref=float(r.drv.v_ref[r.drv.idx]),
                                      brake=r.last_ctl.brake if r.last_ctl else 0,
                                      finished=r.t_finish is not None, dnf=r.dnf,
                                      race_intent=r.drv.dbg.get('race_intent', 'race')) for r in racers}
                contacts = []
                for r in racers:
                    for contact in r.col_events[seen_contacts[r.name]:]:
                        other = contact.get("other_name", "")
                        names = [r.name] + ([other] if other in states else [])
                        contacts.append(dict(t=round(max(0, contact["t0"] - clock_origin - dt), 3),
                                             cars=names, other=contact["other"], impulse=contact["impulse"]))
                    seen_contacts[r.name] = len(r.col_events)
                for event in moments.update(film_t, states, contacts):
                    director.focus_event(event, film_t)
            else:
                for r in racers:
                    r.car.apply_control(carla.VehicleControl(brake=1.0))
            director.prepare(film_t)
            frame = world.tick()
            director.capture(frame, write=steps % sample_every == 0)
            if green and telemetry:
                telemetry.step(race_t, frame, racers, world, truth)
            if steps % 2 == 0:
                speeds = {}
                for r in racers:
                    if r.car.is_alive:
                        velocity = r.car.get_velocity()
                        speeds[r.name] = round(math.hypot(velocity.x, velocity.y) * 3.6, 1)
                    else:
                        speeds[r.name] = None
                summary["speed_samples"].append(dict(t=round(film_t, 2), speeds=speeds,
                    pace_caps={r.name: r.drv.race_speed_cap for r in racers}))
                summary["camera_samples"].append(dict(t=round(film_t, 2), duel=director.duel,
                                                      finish=director.finish_mode,
                                                      source=('finish' if director.director_source == len(director.cameras)-1
                                                              else racers[director.director_source-1].name)))
            if steps % 20 == 0:
                state = [dict(car=r.name, strategy=type(r.drv).__name__, s=round(float(r.path.s[r.drv.idx]), 1),
                              speed=round(r.drv.dbg.get("v", 0.0) * 3.6, 1), hits=len(r.hits),
                              finished=r.t_finish, dnf=r.dnf, brake_reason=r.drv.dbg.get("brake_reason", "none"),
                              x=round(r.drv.pose[0], 2), y=round(r.drv.pose[1], 2),
                              curvature=round(float(r.path.kappa[r.drv.idx]), 4),
                              race_intent=r.drv.dbg.get('race_intent', 'race')) for r in racers]
                summary["samples"].append(dict(t=round(film_t, 2), cars=state, duel=director.duel))
                if steps % 200 == 0:
                    print("FILM %.1fs / race %.1fs | %s | wall %.0fs" % (
                        film_t, race_t, " | ".join("%s %.0fm %.0fkm/h" % (s["car"], s["s"], s["speed"]) for s in state),
                        time.monotonic() - wall_start), flush=True)
            steps += 1
            if all(r.done for r in racers):
                last = max(r.t_finish or 0.0 for r in racers)
                if race_t >= last + args.after_finish:
                    break
            # A stalled car is retired individually; the other cameras and racers keep running.
        return race_t
    finally:
        summary["duration"] = steps * dt
        summary["race_duration"] = race_t
        summary["shots"] = director.rows
        summary["cars"] = [dict(name=r.name, model=r.car.type_id, strategy=type(r.drv).__name__, finish=r.t_finish,
                                finish_film_time=(r.finish_world_time - clock_origin - dt
                                                  if r.finish_world_time is not None and clock_origin is not None
                                                  else None),
                                despawned=r.despawned,
                                vmax_kmh=r.vmax * 3.6, collisions=len(r.hits), dnf=r.dnf) for r in racers]
        with open(os.path.join(args.cinematic, "film.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("FILM RESULTS:", json.dumps(summary["cars"]), flush=True)
        director.close()
