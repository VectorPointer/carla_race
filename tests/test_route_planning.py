"""Route planning regressions for compact maps and disconnected destinations."""
import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import carla
import networkx as nx
import numpy as np

from carla_race.planner import long_route


def leg(start, target):
    return [(SimpleNamespace(transform=carla.Transform(carla.Location(
        x=start.x + float(t) * (target.x - start.x),
        y=start.y + float(t) * (target.y - start.y)))), None)
        for t in np.linspace(0, 1, 15)]


class RoutePlanningTests(unittest.TestCase):
    def world(self, xs):
        world_map = SimpleNamespace(name='Town10HD_Opt', get_spawn_points=lambda: [
            carla.Transform(carla.Location(x=x)) for x in xs])
        return SimpleNamespace(get_map=lambda: world_map)

    def distance(self, route):
        points = [wp.transform.location for wp, _ in route]
        return sum(a.distance(b) for a, b in zip(points, points[1:]))

    def test_compact_map_builds_full_length_without_300m_destinations(self):
        planner = Mock(trace_route=Mock(side_effect=leg))
        with patch('carla_race.planner.GlobalRoutePlanner', return_value=planner):
            route = long_route(self.world([-90, 0, 90]), carla.Location(), 5600, random.Random(1))
        self.assertGreaterEqual(self.distance(route), 5600)

    def test_small_legs_do_not_silently_stop_after_50_attempts(self):
        planner = Mock(trace_route=Mock(side_effect=leg))
        with patch('carla_race.planner.GlobalRoutePlanner', return_value=planner):
            route = long_route(self.world([0, 15]), carla.Location(), 1000, random.Random(1))
        self.assertGreater(planner.trace_route.call_count, 50)
        self.assertGreaterEqual(self.distance(route), 1000)

    def test_unreachable_far_destination_tries_reachable_nearer_one(self):
        def trace(start, target):
            if target.x == 500:
                raise nx.NetworkXNoPath('Disconnected road')
            return leg(start, target)
        planner = Mock(trace_route=Mock(side_effect=trace))
        with patch('carla_race.planner.GlobalRoutePlanner', return_value=planner):
            route = long_route(self.world([0, 80, 500]), carla.Location(), 300, random.Random(1))
        self.assertGreaterEqual(self.distance(route), 300)
        self.assertEqual(planner.trace_route.call_args_list[0][0][1].x, 500)
        self.assertTrue(all(wp.transform.location.x <= 80 for wp, _ in route))

    def test_unreachable_map_reports_checked_destinations(self):
        planner = Mock(trace_route=Mock(side_effect=nx.NetworkXNoPath))
        with patch('carla_race.planner.GlobalRoutePlanner', return_value=planner):
            with self.assertRaisesRegex(RuntimeError, 'Town10HD_Opt after 0 / 500 m'):
                long_route(self.world([80, 150]), carla.Location(), 500, random.Random(1))
        self.assertEqual(planner.trace_route.call_count, 2)


if __name__ == '__main__':
    unittest.main()
