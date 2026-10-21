"""Visible, non-colliding finish markings, refreshed while the race is running."""
import math

import carla
import numpy as np


class FinishLine:
    def __init__(self, world, path, distance):
        self.world, self.distance = world, distance
        i = int(np.clip(np.searchsorted(path.s, distance), 0, len(path) - 1))
        yaw = float(path.yaw[i])
        self.forward = carla.Location(x=math.cos(yaw), y=math.sin(yaw))
        self.right = carla.Location(x=-math.sin(yaw), y=math.cos(yaw))
        self.center = carla.Location(x=float(path.xy[i, 0]), y=float(path.xy[i, 1]), z=float(path.z[i]) + .07)
        self.lo, self.hi = float(path.rel_lo[i] - 1.2), float(path.rel_hi[i] + 1.2)

    def point(self, along, across, up=0.0):
        return self.center + self.forward * along + self.right * across + carla.Location(z=up)

    def draw(self, show_text=False):
        # Short-lived marks avoid leaving permanent debug geometry after a race.
        life = .06
        # Debug line thickness is rendered in screen space. Using many thick
        # longitudinal strokes for checker cells made a jagged, slanted edge.
        # One transverse stripe has exactly the same plane as the timing gate.
        self.world.debug.draw_line(self.point(0, self.lo + 1.2), self.point(0, self.hi - 1.2),
                                   thickness=.18, color=carla.Color(1, 1, 1),
                                   life_time=life, persistent_lines=False)
        for edge in (self.lo - .3, self.hi + .3):
            self.world.debug.draw_line(self.point(0, edge), self.point(0, edge, 5.5), thickness=.15,
                                       color=carla.Color(1, 1, 1), life_time=life, persistent_lines=False)
        self.world.debug.draw_line(self.point(0, self.lo - .3, 5.5), self.point(0, self.hi + .3, 5.5),
                                   thickness=.18, color=carla.Color(1, 1, 1),
                                   life_time=life, persistent_lines=False)
        if show_text:
            self.world.debug.draw_string(self.point(0, (self.lo + self.hi) / 2, 5.8), "FINISH",
                                         draw_shadow=True, color=carla.Color(8, 8, 8),
                                         life_time=life, persistent_lines=False)

    def camera_pose(self):
        from carla_race.cinematic import look_at
        eye = self.point(-22, (self.lo + self.hi) / 2, 11)
        return look_at(eye, self.point(5, (self.lo + self.hi) / 2, 1.0))

    def photo_camera_pose(self):
        """Elevated finish view from inside the road, clear of roadside walls.

        The visible stripe extends 1.2 m beyond the driving bounds on either
        side. Do not use that extra width to place the camera outside the road.
        """
        from carla_race.cinematic import look_at
        middle = (self.lo + self.hi) / 2
        inside_edge = max(middle, self.hi - 2.2)
        return look_at(self.point(-3, inside_edge, 14),
                       self.point(-3, middle, .9))

    def front_distance(self, vehicle):
        """Leading bumper support point relative to the actual finish plane."""
        vertices = vehicle.bounding_box.get_world_vertices(vehicle.get_transform())
        return max((p.x - self.center.x) * self.forward.x + (p.y - self.center.y) * self.forward.y
                   for p in vertices)

    @staticmethod
    def crossing_time(previous, current):
        """Interpolate a negative-to-positive plane crossing between physics ticks."""
        if previous is None or previous[1] >= 0 or current[1] < 0:
            return None
        fraction = -previous[1] / (current[1] - previous[1])
        return previous[0] + fraction * (current[0] - previous[0])
