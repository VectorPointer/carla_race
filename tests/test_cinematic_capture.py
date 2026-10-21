"""The director reuses a rigid camera's exact frame rather than a lagging world camera."""
import unittest
from unittest.mock import Mock

import carla
import numpy as np

from carla_race.cinematic import Director, relative_pose
from carla_race.finish import FinishLine
from carla_race.planner import Path


class CaptureTests(unittest.TestCase):
    def test_rigid_mount_preserves_world_framing_on_tilted_and_rotated_cars(self):
        pose = carla.Transform(carla.Location(12, -31, 7), carla.Rotation(-25, 82, 3))
        for yaw, pitch, roll in [(0, 0, 0), (134, 8, -7), (-178, -5, 11)]:
            parent = carla.Transform(carla.Location(25, 13, 2), carla.Rotation(pitch, yaw, roll))
            local = relative_pose(parent, pose)
            np.testing.assert_allclose(np.asarray(parent.get_matrix()) @ np.asarray(local.get_matrix()),
                                       pose.get_matrix(), atol=1e-5)

    def test_director_writes_the_selected_sensor_frame_without_a_second_capture(self):
        d = Director.__new__(Director)
        d.world = Mock()
        d.cameras = [Mock(), Mock(), Mock()]
        d.director_source = 1
        image = d.cameras[1].frame.return_value
        d.capture(123)
        d.cameras[0].frame.assert_not_called()
        d.cameras[1].frame.assert_called_once_with(123, True)
        d.cameras[0].write_image.assert_called_once_with(image)
        d.world.get_spectator.return_value.set_transform.assert_called_once_with(image.transform)

    def test_finish_stripe_is_one_straight_segment_in_the_timing_plane(self):
        path = Path(np.column_stack([np.arange(10.), np.zeros(10)]), 1.)
        path.rel_lo[:], path.rel_hi[:] = -4., 4.
        world = Mock()
        line = FinishLine(world, path, 5)
        line.draw()
        a, b = world.debug.draw_line.call_args_list[0][0][:2]
        for p in (a, b):
            self.assertAlmostEqual((p-line.center).x*line.forward.x+(p-line.center).y*line.forward.y, 0)
            self.assertAlmostEqual(p.z, line.center.z)
        self.assertAlmostEqual(a.distance(b), 8.)


if __name__ == '__main__':
    unittest.main()
