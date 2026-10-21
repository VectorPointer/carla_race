"""A close finish remains a physical race, measured at the front of each car."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import carla
import numpy as np

from carla_race.cinematic import grid_camera_pose
from carla_race.finish import FinishLine
from carla_race.race_director import PackPace
from carla_race.planner import Path


class FinishDuelTests(unittest.TestCase):
    def racers(self):
        racers = []
        for name, index, speed in [('leader',1000,40.), ('chaser',970,35.)]:
            drv = SimpleNamespace(idx=index, p=SimpleNamespace(v_top=65), lim=SimpleNamespace(v_top=65),
                                  dbg={'v':speed}, v_ref=np.full(4001,45.))
            racers.append(SimpleNamespace(name=name,drv=drv,finish_s=4000.,done=False,manual=None,
                                          car=Mock(is_alive=True),path=SimpleNamespace(s=np.arange(4001.))))
        return racers

    def test_close_finish_reduces_only_the_leader_without_a_low_cruise_target(self):
        leader, chaser = self.racers()
        pace = PackPace([leader,chaser], close_finish=True)
        for _ in range(400):
            pace.update(.05)
        self.assertGreaterEqual(leader.drv.race_speed_cap, 28.)
        self.assertLess(leader.drv.race_speed_cap, 40.)
        self.assertEqual(chaser.drv.race_speed_cap, float('inf'))
        leader.car.apply_control.assert_not_called()

    def test_last_100m_are_an_unrestricted_sprint(self):
        leader, chaser = self.racers()
        leader.drv.idx, chaser.drv.idx = 3950,3945
        PackPace([leader,chaser], close_finish=True).update(.05)
        self.assertEqual(leader.drv.race_speed_cap, float('inf'))
        self.assertEqual(chaser.drv.race_speed_cap, float('inf'))

    def test_losing_the_lead_immediately_releases_the_old_leader(self):
        leader, chaser = self.racers()
        pace = PackPace([leader,chaser], close_finish=True)
        pace.update(.05)
        self.assertLess(leader.drv.race_speed_cap, float('inf'))
        chaser.drv.idx = 1030
        pace.update(.05)
        self.assertEqual(leader.drv.race_speed_cap, float('inf'))
        self.assertNotIn(leader.name, pace.caps)

    def test_high_performance_leader_can_regroup_with_a_slower_chaser(self):
        leader, chaser = self.racers()
        leader.drv.v_ref[:] = 60.
        pace = PackPace([leader,chaser], close_finish=True)
        for _ in range(400):
            pace.update(.05)
        self.assertGreaterEqual(leader.drv.race_speed_cap, 30.)
        self.assertLessEqual(leader.drv.race_speed_cap, chaser.drv.dbg['v'])
        self.assertEqual(chaser.drv.race_speed_cap, float('inf'))

    def test_regrouping_starts_before_the_leader_escapes_the_start_straight(self):
        leader, chaser = self.racers()
        leader.drv.idx, chaser.drv.idx = 100,70
        PackPace([leader,chaser], close_finish=True).update(.05)
        self.assertLess(leader.drv.race_speed_cap, float('inf'))

    def test_winner_crossing_does_not_restrict_second_place(self):
        winner, second = self.racers()
        third = self.racers()[1]
        third.name, third.drv.idx = 'third', 500
        pace = PackPace([winner,second,third], close_finish=True)
        pace.update(.05)
        winner.done, winner.t_finish = True, 100.
        second.drv.race_speed_cap = 20.
        pace.caps[second.name] = 20.
        pace.update(.05)
        self.assertEqual(second.drv.race_speed_cap, float('inf'))
        self.assertEqual(third.drv.race_speed_cap, float('inf'))
        self.assertEqual(pace.caps, {})

    def test_breakaway_pair_can_coast_without_limiting_the_pursuers(self):
        leader, second = self.racers()
        third, fourth = self.racers()
        third.name, fourth.name = 'third', 'fourth'
        third.drv.idx, fourth.drv.idx = 880, 870
        third.drv.dbg['v'] = fourth.drv.dbg['v'] = 35.
        pace = PackPace([leader, second, third, fourth], close_finish=True)
        for _ in range(100):
            pace.update(.05)
        for front in (leader,second):
            self.assertGreaterEqual(front.drv.race_speed_cap,32.)
            self.assertLess(front.drv.race_speed_cap,40.)
        for pursuer in (third,fourth):
            self.assertEqual(pursuer.drv.race_speed_cap,float('inf'))
        # Once the field closes there is no permanent restriction on P2.
        third.drv.idx = 960
        pace.update(.05)
        self.assertEqual(second.drv.race_speed_cap,float('inf'))

    def test_nose_crossing_does_not_use_the_actor_center(self):
        path = Path(np.column_stack([np.arange(10.),np.zeros(10)]),1.)
        path.rel_lo[:], path.rel_hi[:] = -4.,4.
        line = FinishLine(Mock(),path,0)
        car = Mock()
        car.bounding_box = carla.BoundingBox(carla.Location(),carla.Vector3D(3,1,1))
        car.get_transform.return_value = carla.Transform(carla.Location(x=-2.5))
        self.assertAlmostEqual(line.front_distance(car), .5)
        self.assertAlmostEqual(line.crossing_time((1.,-2.),(1.05,1.)), 1.+.05*2/3)
        self.assertIsNone(line.crossing_time((1.,-2.),(1.05,-1.)))

    def test_photo_camera_stays_above_and_inside_the_driving_bounds(self):
        path = Path(np.column_stack([np.arange(10.),np.zeros(10)]),1.)
        path.rel_lo[:], path.rel_hi[:] = -4.,4.
        line = FinishLine(Mock(),path,5)
        pose = line.photo_camera_pose()
        lateral = (pose.location.x-line.center.x)*line.right.x + (pose.location.y-line.center.y)*line.right.y
        self.assertLessEqual(lateral, path.rel_hi[5]-1.)
        self.assertGreaterEqual(lateral, path.rel_lo[5]+1.)
        self.assertGreaterEqual(pose.location.z-line.center.z, 8.)
        target = line.point(-3,(line.lo+line.hi)/2,.9)
        direction = target-pose.location
        forward = pose.get_forward_vector()
        alignment = (direction.x*forward.x+direction.y*forward.y+direction.z*forward.z)/direction.length()
        self.assertGreater(alignment, .999)

    def test_grid_view_contains_all_four_starting_positions(self):
        racers=[]
        for x,y in [(0,0),(0,3.5),(-16,0),(-16,3.5)]:
            car=Mock()
            car.get_location.return_value=carla.Location(x=x,y=y)
            car.get_transform.return_value=carla.Transform(carla.Location(x=x,y=y))
            racers.append(SimpleNamespace(car=car))
        transform=grid_camera_pose(racers)
        matrix=np.linalg.inv(np.array(transform.get_matrix()))
        for r in racers:
            p=r.car.get_location()
            local=matrix@np.array([p.x,p.y,p.z,1])
            f=1280/(2*np.tan(np.radians(78)/2))
            x,y=640+f*local[1]/local[0],360-f*local[2]/local[0]
            self.assertTrue(40<x<1240 and 40<y<680)


if __name__ == '__main__':
    unittest.main()
