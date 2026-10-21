"""Original driving stays independent from the Town04 video entry point."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import carla
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import race
import race_cinematic
from carla_race.cinematic import SCENIC_CHECKPOINTS, scenic_route
from carla_race.cinematic_driver import (
    CinematicDriver, CinematicMPCDriver, CinematicNonlinearStateFeedbackDriver,
    CinematicParams, CinematicStateFeedbackDriver,
)
from carla_race.driver import Driver, MPCDriver, NonlinearStateFeedbackDriver, Params, StateFeedbackDriver
from carla_race.planner import Path as RacePath
from carla_race.race_director import PackPace


class CinematicIsolationTests(unittest.TestCase):
    def test_entry_points_use_separate_driving_policies(self):
        self.assertIs(race.Driver, Driver)
        self.assertIs(race.Params, Params)
        self.assertIs(race_cinematic.Driver, CinematicDriver)
        self.assertIs(race_cinematic.Params, CinematicParams)
        self.assertIsNot(Driver.step, CinematicDriver.step)
        self.assertFalse(hasattr(Params(), 'launch_hold'))

    def test_lateral_controllers_and_physics_adaptation_are_shared(self):
        for cinematic, original in [(CinematicDriver, Driver),
                                    (CinematicStateFeedbackDriver, StateFeedbackDriver),
                                    (CinematicNonlinearStateFeedbackDriver, NonlinearStateFeedbackDriver),
                                    (CinematicMPCDriver, MPCDriver)]:
            self.assertIs(cinematic._lateral_delta, original._lateral_delta)
            self.assertIs(cinematic._adapt, original._adapt)
        self.assertEqual(StateFeedbackDriver.k_y, .6)
        self.assertEqual(NonlinearStateFeedbackDriver.k_psi, 2.3)

    def test_original_stops_at_path_end_while_cinematic_keeps_racing(self):
        def driver(cls, params):
            d = cls.__new__(cls)
            d.p = params
            d.path = RacePath(np.column_stack([np.arange(100.), np.zeros(100)]), 1.)
            d.lim = SimpleNamespace(v_top=65., accel=lambda v: 6.)
            d.a_lat, d.brake_decel, d.accel_scale, d.t = 9., 7.5, 1., 0.
            d._replan()
            return d
        self.assertEqual(driver(Driver, Params()).v_ref[-1], 0)
        self.assertGreater(driver(CinematicDriver, CinematicParams()).v_ref[-1], 0)

    def test_cybertruck_and_police_are_on_rear_row(self):
        self.assertEqual(race_cinematic.CARS[:2], ['vehicle.ford.mustang', 'vehicle.audi.tt'])
        self.assertEqual(race_cinematic.CARS[2:], ['vehicle.tesla.cybertruck', 'vehicle.dodge.charger_police_2020'])

    def test_cinematic_loads_town04_and_rejects_other_maps(self):
        with patch.object(sys, 'argv', ['race_cinematic.py']), contextlib.redirect_stdout(io.StringIO()):
            with patch.object(race_cinematic, 'connect', side_effect=RuntimeError('connection boundary')) as connect:
                with self.assertRaisesRegex(RuntimeError, 'connection boundary'):
                    race_cinematic.main()
        connect.assert_called_once_with(map_name='Town04', timeout=180.)
        with patch.object(sys, 'argv', ['race_cinematic.py', '--map', 'Town10HD_Opt']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                race_cinematic.main()
        self.assertEqual(error.exception.code, 2)

    def test_scenic_uses_astar_through_same_ordered_checkpoints(self):
        world = Mock()
        world.get_map.return_value.name = 'Town04'
        points = [carla.Transform(carla.Location(x=i)) for i in range(301)]
        world.get_map.return_value.get_spawn_points.return_value = points
        outside = carla.Location(x=-250, y=-140)
        world.get_map.return_value.get_waypoint.return_value.transform.location = outside
        start = carla.Location(x=205)
        planner = Mock()
        def trace(a, b):
            return [(SimpleNamespace(transform=carla.Transform(a)), None),
                    (SimpleNamespace(transform=carla.Transform(b)), None)]
        planner.trace_route.side_effect = trace
        extension = trace(points[135].location, carla.Location(x=136))
        with patch('agents.navigation.global_route_planner.GlobalRoutePlanner', return_value=planner):
            with patch('carla_race.cinematic.flowing_route', return_value=extension) as flowing:
                route, finish = scenic_route(world, start, 600)
        targets = [call[0][1].x for call in planner.trace_route.call_args_list]
        self.assertEqual(targets, [-250] + list(SCENIC_CHECKPOINTS))
        self.assertEqual(finish.x, 135)
        self.assertEqual(route[-1][0].transform.location.x, 136)
        flowing.assert_called_once_with(world, finish, 600)

    def test_pacing_trims_only_front_cars_and_keeps_a_high_target(self):
        racers = []
        for i, index in enumerate([250, 180, 100, 20]):
            drv = SimpleNamespace(idx=index, p=CinematicParams(), lim=SimpleNamespace(v_top=65),
                                  v_ref=np.full(301, 40.), dbg={'v': 35.})
            racers.append(SimpleNamespace(name='car%d' % i, done=False, manual=None, drv=drv,
                                          car=Mock(is_alive=True), path=SimpleNamespace(s=np.arange(301.)),
                                          finish_s=1000.))
        PackPace(racers).update(.05)
        for r in racers[:1]:
            self.assertGreaterEqual(r.drv.race_speed_cap, 35.)
            self.assertLess(r.drv.race_speed_cap, float('inf'))
        for r in racers[1:]:
            self.assertEqual(r.drv.race_speed_cap, float('inf'))
        for r in racers:
            r.car.apply_control.assert_not_called()


if __name__ == '__main__':
    unittest.main()
