"""Regressions for racing through the finish and the synchronized launch behaviour."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import carla
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from race_cinematic import Racer, grid
from carla_race.cinematic_driver import CinematicDriver as Driver, CinematicParams as Params
from carla_race.cinematic import Director, duel_camera_pose
from carla_race.race_director import PackPace
from carla_race.planner import Path as RacePath


class RaceFlowTests(unittest.TestCase):
    def racer(self):
        r = Racer.__new__(Racer)
        r.dnf, r.t_finish, r.drive_on = False, None, True
        r.despawned, r.despawn_after, r.despawn_delay = False, 60.0, 2.0
        r.finish_s, r.path = 50.0, SimpleNamespace(s=np.arange(101.0))
        r.manual, r.dt, r.vmax = None, 0.05, 0.0
        r.drv = Mock(idx=51, dbg={"v": 30.0})
        r.drv.step.return_value = carla.VehicleControl(throttle=1.0), False
        r.car, r.destroy, r._stalled = Mock(), Mock(), Mock(return_value=False)
        return r

    def test_finish_records_once_and_keeps_driving(self):
        r = self.racer()
        r.step(1.0, 20)
        self.assertEqual(r.t_finish, 1.0)
        self.assertTrue(r.done)
        self.assertEqual(r.last_ctl.brake, 0.0)
        r.step(1.05, 21)
        self.assertEqual(r.t_finish, 1.0)
        self.assertEqual(r.car.apply_control.call_count, 2)
        r.destroy.assert_not_called()

    def test_finisher_disappears_only_after_clearance_and_visible_delay(self):
        r = self.racer()
        r.finish_s, r.t_finish, r.drv.idx = 40.0, 1.0, 100
        r.step(2.0, 40)
        r.destroy.assert_not_called()
        r.step(3.05, 61)
        r.destroy.assert_called_once()
        self.assertTrue(r.despawned)
        count = r.drv.step.call_count
        r.step(3.1, 62)
        self.assertEqual(r.drv.step.call_count, count)

    def test_retired_car_no_longer_drives(self):
        r = self.racer()
        r._stalled.return_value = True
        r.step(20.0, 400)
        self.assertTrue(r.dnf)
        r.destroy.assert_called_once()
        r.car.apply_control.assert_not_called()

    def test_comparison_pace_is_unchanged(self):
        r = self.racer()
        r.drv.race_speed_cap = 12.0
        PackPace([r], enabled=False).update(.05)
        self.assertEqual(r.drv.race_speed_cap, float("inf"))

    def test_pack_pace_smoothly_reduces_the_leaders_advantage(self):
        first, last = self.racer(), self.racer()
        for r, name, index in ((first, "car1", 50), (last, "car2", 20)):
            r.name, r.finish_s, r.drv.idx = name, 1000.0, index
            r.drv.p, r.drv.lim = Params(), SimpleNamespace(v_top=65.0)
            r.drv.dbg = {"v": 20.0}
            r.drv.v_ref = np.full(101, 20.0)
        pace = PackPace([first, last])
        pace.caps = {"car1": 20.0, "car2": 20.0}
        pace.update(.05)
        self.assertLess(first.drv.race_speed_cap, last.drv.race_speed_cap)
        self.assertLessEqual(abs(first.drv.race_speed_cap - 20.0), .151)
        first.car.apply_control.assert_not_called()
        first.car.set_transform.assert_not_called()

    def test_grouping_preserves_high_attainable_speed_even_with_distant_rivals(self):
        first, last = self.racer(), self.racer()
        for r, name, index in ((first, "car1", 50), (last, "car2", 20)):
            r.name, r.finish_s, r.drv.idx = name, 1000.0, index
            r.drv.p, r.drv.lim = Params(), SimpleNamespace(v_top=65.0)
            r.drv.v_ref, r.drv.dbg = np.full(101, 40.0), {"v": 20.0}
        pace = PackPace([first, last])
        pace.caps["car1"] = 14.0  # Old slow grouping targets must not survive on a fast straight.
        pace.update(.05)
        self.assertGreaterEqual(first.drv.race_speed_cap, 35.0)
        first.drv.idx, last.drv.idx = 100, 0
        pace.update(.05)
        self.assertGreaterEqual(first.drv.race_speed_cap, 35.0)
        self.assertLess(first.drv.race_speed_cap, 40.0)

    def test_pedals_accelerate_on_a_free_passing_path_below_the_corner_profile(self):
        d = Driver.__new__(Driver)
        d.p, d.integral, d.brake_decel = Params(), 0.0, 8.0
        throttle, brake, reason = d._pedal_targets(20, 40, 45, -7, "corner", .05)
        self.assertGreater(throttle, .9)
        self.assertEqual((brake, reason), (0.0, "none"))

    def test_traffic_target_does_not_enable_unrelated_corner_feedforward(self):
        d = Driver.__new__(Driver)
        d.p, d.integral, d.brake_decel = Params(), 0.0, 8.0
        throttle, brake, reason = d._pedal_targets(20, 18, 45, -7, "traffic", .05)
        self.assertEqual(throttle, 0.0)
        self.assertAlmostEqual(brake, d.p.traffic_brake_max)
        self.assertEqual(reason, "traffic")

    def test_planned_corner_braking_remains_and_small_overspeed_coasts(self):
        d = Driver.__new__(Driver)
        d.p, d.integral, d.brake_decel = Params(), 0.0, 8.0
        throttle, brake, reason = d._pedal_targets(30, 30, 30, -4, "corner", .05)
        self.assertGreater(brake, .4)
        self.assertEqual(reason, "corner")
        self.assertEqual(d._pedal_targets(30.5, 30, 30, 0, "corner", .05), (0.0, 0.0, "none"))

    def test_pacing_only_lifts_throttle_and_comparison_is_identical(self):
        d = Driver.__new__(Driver)
        d.race_speed_cap = 20.0
        self.assertEqual(d._pace_throttle(.8, 16.0), .8)
        self.assertEqual(d._pace_throttle(.8, 20.0), .8)
        self.assertAlmostEqual(d._pace_throttle(.8, 21.0), .4)
        self.assertEqual(d._pace_throttle(.8, 22.0), 0.0)
        d.race_speed_cap = float("inf")
        self.assertEqual(d._pace_throttle(.8, 24.0), .8)

    def straight_driver(self, low=-4.5, high=4.5):
        d = Driver.__new__(Driver)
        d._race_tactic = Mock()
        n = 120
        d.p, d.a_lat = Params(), 9.0
        d.lim, d.accel_scale = SimpleNamespace(accel=lambda speed: 6.0), 1.0
        d.path = RacePath(np.column_stack([np.arange(float(n)), np.zeros(n)]), 1.)
        d.path.rel_lo[:], d.path.rel_hi[:] = low, high
        d.idx, d.offset, d.off_slope, d.target, d.track_err = 0, 0.0, 0.0, 0.0, 0.0
        d.half_w, d.half_l = .9, 2.2
        d.v_ref, d.race_speed_cap = np.full(n, 20.0), float("inf")
        d.t, d.t_obs = 8.0, 8.0
        d.man = dict(s0=0.0, o0=0.0, m0=0.0, target=0.0, length=1.0)
        return d

    def test_launch_prediction_requires_time_to_accelerate(self):
        d = self.straight_driver()
        times = d._prediction_times(np.arange(30), 0.0)
        self.assertGreater(times[10], 1.5)
        self.assertLess(times[10], 2.1)
        times = d._prediction_times(np.arange(30), 20.0)
        self.assertAlmostEqual(times[10], .5)

    def test_emergency_braking_requires_closing_on_the_rival(self):
        d = self.straight_driver()
        self.assertFalse(d._imminent_conflict(-2.4, 20.9, 22.5))
        self.assertFalse(d._imminent_conflict(-2.4, 22, 22))
        self.assertTrue(d._imminent_conflict(.5, 22, 15))
        self.assertTrue(d._imminent_conflict(.5, 22, 0))

    def test_slow_leader_creates_a_passing_opportunity_when_lane_is_free(self):
        d = self.straight_driver()
        d.t = d.p.launch_hold + 1.0  # past the standing start, where lanes are held
        leader = (np.array([24.0, 0.0]), 0.0, np.array([2.2, .9]), np.array([8.0, 0.0]), True)
        best, _ = d._choose(np.arange(100), 16.0, [leader])
        self.assertGreater(abs(best[0]["target"]), 2.0)
        self.assertFalse(np.isfinite(best[1][2]))

    def test_predicted_conflict_uses_present_bumper_gap_for_braking(self):
        d = self.straight_driver()
        leader = (np.array([18., 0.]), 0., np.array([2.2, .9]), np.array([8., 0.]), True)
        _, _, gap, speed, _, _ = d._candidate(np.arange(100), 0., 16., [leader], 20.)
        self.assertAlmostEqual(gap, 18. - 2.2 - 2.2)
        self.assertAlmostEqual(speed, 8.)
        self.assertFalse(d._imminent_conflict(gap, 16., speed))

    def test_adjacent_nose_ahead_does_not_impose_a_following_stop(self):
        d = self.straight_driver()
        d.pose = (0.,0.,0.,0.)
        neighbor = dict(s=(-1.,4.),xy=np.array([1.5,3.2]),ext=np.array([2.5,1.]))
        self.assertFalse(d._track_ahead(neighbor,0.))
        neighbor['xy'] = np.array([1.5,0.])
        self.assertTrue(d._track_ahead(neighbor,0.))
        neighbor.update(s=(8.,13.),xy=np.array([10.5,3.2]))
        self.assertTrue(d._track_ahead(neighbor,0.))

    def test_free_pass_does_not_inherit_the_avoided_rivals_slow_profile(self):
        d = self.straight_driver()
        path = RacePath.__new__(RacePath)
        path.__dict__.update(vars(d.path))
        path.nearest = Mock(return_value=0)
        d.path = path
        d.v_ref, d.v_ref_tight = np.full(120, 40.0), np.full(120, 10.0)
        d.brake_decel, d.integral, d.t, d.rev = 8.0, 0.0, 8.0, None
        d.steer = d.throttle = d.brake = 0.0
        d.car = Mock()
        d.car.get_transform.return_value = carla.Transform()
        d.car.get_velocity.return_value = carla.Vector3D(x=20)
        d._obstacles = Mock(return_value=[object()])
        d.obs_zone, d.seen = [(25.0, 29.0, 0)], [dict(id=7)]
        d.max_steer = 1.0
        d.lim = SimpleNamespace(steer_factor=lambda speed: 1.0, accel=lambda speed: 6.0)
        d._adapt, d._recover = Mock(), Mock(return_value=None)
        d._lateral_delta = Mock(return_value=(0.0, 0.0, 0.0))
        plan = dict(s0=0.0, o0=0.0, m0=0.0, target=3.2, length=30.0)
        def clear_pass(ii, speed, obstacles):
            pts = np.column_stack([ii, np.full(len(ii), 3.2)])
            return (plan, (0.0, pts, np.inf, 0.0, set(), np.full(len(ii), 3.2))), {0}
        d._choose = Mock(side_effect=clear_pass)
        control, done = d.step(.05, 1)
        self.assertEqual(d.dbg["v_t"], 40.0)
        self.assertGreater(control.throttle, 0.0)
        self.assertEqual(control.brake, 0.0)
        self.assertEqual(d.dbg["brake_reason"], "none")
        self.assertEqual(d.avoided, {7})
        # The nearby rival is now alongside and faster: inflated envelopes overlap,
        # but its increasing lead must not trigger the old full-brake override.
        d.v_ref_tight[:] = 40.0
        def pulling_away(ii, speed, obstacles):
            pts = np.column_stack([ii, np.full(len(ii), 3.2)])
            return (plan, (0.0, pts, -2.4, 22.5, {0}, np.full(len(ii), 3.2))), set()
        d._choose = Mock(side_effect=pulling_away)
        control, done = d.step(.05, 2)
        self.assertGreater(control.throttle, 0.0)
        self.assertEqual(control.brake, 0.0)


    def test_adjacent_car_is_not_a_cheaper_alternative_to_braking(self):
        d = self.straight_driver(low=-4.5, high=0.0)
        leader = (np.array([18.0, 0.0]), 0.0, np.array([2.2, .9]), np.array([8.0, 0.0]), True)
        alongside = (np.array([0.0, -3.2]), 0.0, np.array([2.2, .9]), np.array([16.0, 0.0]), False)
        staying = d._candidate(np.arange(100), 0.0, 16.0, [leader, alongside], 20.0)
        cutting_in = d._candidate(np.arange(100), -3.2, 16.0, [leader, alongside], 12.0)
        self.assertGreater(cutting_in[0], staying[0])

    def test_pack_pace_releases_the_finish(self):
        racers = [self.racer(), self.racer()]
        for i, r in enumerate(racers):
            r.name, r.finish_s, r.drv.idx = "car%d" % i, 100.0, 30 + i
        PackPace(racers).update(.05)
        for r in racers:
            self.assertEqual(r.drv.race_speed_cap, float("inf"))

    def test_duel_cameras_frame_both_competitors(self):
        first, second = Mock(), Mock()
        first.get_transform.return_value = carla.Transform(carla.Location(x=0))
        second.get_transform.return_value = carla.Transform(carla.Location(x=15, y=3.5))
        points = np.array([[0, 0, .8, 1], [15, 3.5, .8, 1]]).T
        for shot in range(4):
            tf = duel_camera_pose(first, second, shot)
            camera = np.asarray(tf.get_inverse_matrix()) @ points
            self.assertTrue(np.all(camera[0] > 0))
            self.assertTrue(np.all(abs(camera[1] / camera[0]) < np.tan(np.radians(39))))
            self.assertTrue(np.all(abs(camera[2] / camera[0]) < np.tan(np.radians(39)) * 720 / 1280))

    def test_finish_camera_stays_fixed_on_the_crossing_tick(self):
        d = Director.__new__(Director)
        d.world, d.finish = Mock(), Mock()
        fixed = carla.Transform(carla.Location(z=12))
        d.finish.camera_pose.return_value = fixed
        d.cameras, d.rows = [Mock(), Mock(), Mock()], []
        d.grid_view = False
        d.args, d.shot, d.target, d.finish_mode = SimpleNamespace(countdown=3.1), None, 0, False
        car = Mock(is_alive=True)
        car.bounding_box = carla.BoundingBox(carla.Location(), carla.Vector3D(2.5, 1., .8))
        car.get_transform.return_value = carla.Transform()
        car.get_location.return_value = carla.Location()
        racer = SimpleNamespace(car=car, done=True, t_finish=10.0, name="car1", finish_s=50.0,
                                path=SimpleNamespace(s=np.arange(101.0)), drv=SimpleNamespace(idx=50))
        d.racers = [racer]
        d.prepare(13.05)  # The race control step is one 0.05 s tick ahead of the film timestamp.
        self.assertTrue(d.finish_mode)
        self.assertEqual(d.director_source, 2)
        d.cameras[-1].sensor.set_transform.assert_not_called()

    def test_paired_grid_has_two_cars_per_row_with_room_between_rows(self):
        class Waypoint:
            lane_type = carla.LaneType.Driving
            def __init__(self, x, lane=-1):
                self.x, self.lane_id = x, lane
                self.transform = carla.Transform(carla.Location(x=x, y=3.5 * (-lane - 1)))
            def get_left_lane(self):
                return Waypoint(self.x, -2) if self.lane_id == -1 else None
            def get_right_lane(self):
                return None
            def previous(self, distance):
                return [Waypoint(self.x - distance, self.lane_id)]
        world = Mock()
        world.get_map.return_value.get_waypoint.return_value = Waypoint(0.0)
        slots = grid(world, carla.Transform(), 4)
        self.assertEqual([p.location.x for p in slots], [0.0, 0.0, -8.0, -8.0])
        self.assertEqual([p.location.y for p in slots], [0.0, 3.5, 0.0, 3.5])

    def test_starting_queue_does_not_trigger_reverse(self):
        d = Driver.__new__(Driver)
        d.p, d.t, d.rev = Params(), 1.0, None
        d.stuck_t, d.free_t = 20.0, 0.0
        control = d._recover(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, .05, False)
        self.assertIsNone(control)
        self.assertIsNone(d.rev)
        self.assertEqual(d.stuck_t, 0.0)

    def test_revisited_road_keeps_obstacles_on_the_current_pass(self):
        p = RacePath.__new__(RacePath)
        straight = np.column_stack([np.arange(100.0), np.zeros(100)])
        p.xy = np.vstack([straight, straight])
        p.s = np.arange(len(p.xy), dtype=float)
        p._tree = Mock()
        p._tree.query.return_value = np.array([0.0, 0.0]), np.array([10, 90])
        indices, inside = p.nearest_many(np.array([[10.0, 0.0], [90.0, 0.0]]), 100, 150)
        self.assertEqual(indices.tolist(), [110, 90])
        self.assertEqual(inside.tolist(), [True, False])

    def test_speed_profile_has_no_artificial_stop(self):
        d = Driver.__new__(Driver)
        d.p = Params()
        d.path = Mock()
        d.path.__len__ = Mock(return_value=100)
        d.path.profile.return_value = np.ones(100) * 40.0
        d.lim = SimpleNamespace(v_top=65.0)
        d.a_lat, d.brake_decel, d.accel_scale, d.t = 9.0, 7.5, 1.0, 0.0
        d._room_out = Mock(return_value=np.ones(100))
        d._replan()
        self.assertEqual(d.path.profile.call_count, 2)
        for call in d.path.profile.call_args_list:
            self.assertEqual(call[1]["v_end"], float("inf"))

    def test_launch_holds_lane_when_free(self):
        d = Driver.__new__(Driver)
        d._race_tactic = Mock()
        d.p, d.t = Params(), 0.5
        d.path = SimpleNamespace(s=np.arange(101.0))
        d.man = {"target": 1.0, "o0": 1.0, "length": 10.0}
        candidate = (0.0, np.zeros((5, 2)), np.inf, 0.0, set(), np.zeros(5))
        d._candidate = Mock(return_value=candidate)
        best, _ = d._choose(np.arange(5), 5.0, [])
        self.assertIs(best[0], d.man)
        self.assertEqual(d._candidate.call_count, 1)

    def test_launch_still_avoids_a_blocked_lane(self):
        d = Driver.__new__(Driver)
        d._race_tactic = Mock()
        d.p, d.t, d.t_obs = Params(), 0.5, 0.5
        d.path = SimpleNamespace(s=np.arange(101.0))
        d.idx, d.offset, d.off_slope = 0, 0.0, 0.0
        d.man = {"target": 0.0, "o0": 0.0, "length": 10.0}
        d._candidate = Mock(return_value=(10.0, np.zeros((5, 2)), 1.0, 0.0, {0}, np.zeros(5)))
        d._swerve_lengths = Mock(return_value=[10.0, 5.0])
        d._choose(np.arange(5), 5.0, [object()])
        self.assertGreater(d._candidate.call_count, 1)


if __name__ == "__main__":
    unittest.main()
