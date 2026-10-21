"""Tactical requests use measured rivals and never weave into an alongside car."""
import unittest
from types import SimpleNamespace

import numpy as np

from carla_race.cinematic_driver import CinematicDriver, CinematicParams


class RaceTacticsTests(unittest.TestCase):
    def driver(self):
        d = CinematicDriver.__new__(CinematicDriver)
        d.p, d.t, d.idx = CinematicParams(), 20., 10
        d.path = SimpleNamespace(ds=1., s=np.arange(200.),
                                 xy=np.column_stack([np.arange(200.), np.zeros(200)]),
                                 yaw=np.zeros(200), kappa=np.zeros(200),
                                 rel_lo=np.full(200, -4.), rel_hi=np.full(200, 4.))
        d.offset, d.half_w, d.half_l = 0., .9, 2.2
        d.race_offset_target, d.race_intent = None, 'race'
        d.race_rear_tracks, d.tactic_until, d.defend_next = [], 0., 0.
        return d

    def test_attack_starts_before_reaching_slower_leader(self):
        d = self.driver()
        obs = [(np.array([40., 0.]), 0., np.array([2., 1.]), np.array([27., 0.]), True)]
        d._race_tactic(np.arange(10, 80), 30., obs)
        self.assertEqual(d.race_intent, 'attack')
        self.assertGreater(abs(d.race_offset_target), 2.5)

    def test_defender_covers_rear_attacker_then_holds_when_alongside(self):
        d = self.driver()
        threat = dict(s=(-18., -14.), xy=np.array([-16., 2.8]), v=np.array([35., 0.]))
        d.race_rear_tracks = [threat]
        d._race_tactic(np.arange(10, 80), 30., [])
        self.assertEqual(d.race_intent, 'defend')
        self.assertAlmostEqual(d.race_offset_target, 2.8)
        threat['s'] = (4., 9.)
        d.t += .5
        d._race_tactic(np.arange(10, 80), 30., [])
        self.assertEqual(d.race_intent,'alongside')
        self.assertEqual(d.race_offset_target,d.offset)

    def test_defender_does_not_cut_across_a_late_fast_attack(self):
        d = self.driver()
        d.race_rear_tracks = [dict(s=(-2.,2.),xy=np.array([0.,2.8]),v=np.array([40.,0.]))]
        d._race_tactic(np.arange(10,80),30.,[])
        self.assertEqual(d.race_intent,'race')

    def test_static_rear_guardrail_is_not_an_alongside_rival(self):
        d = self.driver()
        d.race_rear_tracks = [dict(s=(8.,12.),xy=np.array([10.,3.]),v=np.zeros(2))]
        d._race_tactic(np.arange(10,80),30.,[])
        self.assertEqual(d.race_intent,'race')

    def test_narrow_road_does_not_request_an_impossible_overtake(self):
        d = self.driver()
        d.path.rel_lo[:], d.path.rel_hi[:] = -.5, .5
        obs = [(np.array([40., 0.]), 0., np.array([2., 1.]), np.array([27., 0.]), True)]
        d._race_tactic(np.arange(10, 80), 30., obs)
        self.assertIsNone(d.race_offset_target)

    def test_comparison_mode_has_no_tactical_lane_requests(self):
        d = self.driver()
        d.p.race_tactics = False
        obs = [(np.array([40., 0.]), 0., np.array([2., 1.]), np.array([27., 0.]), True)]
        d._race_tactic(np.arange(10, 80), 30., obs)
        self.assertEqual(d.race_intent, 'race')
        self.assertIsNone(d.race_offset_target)


if __name__ == '__main__':
    unittest.main()
