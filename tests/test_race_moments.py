import unittest

from carla_race.race_moments import RaceMoments


def car(s, v=20, **extra):
    return dict(s=s, x=s, y=0, z=0, yaw=0, v=v, finished=False, **extra)


class RaceMomentsTests(unittest.TestCase):
    def test_sustained_order_change_is_an_overtake(self):
        detector = RaceMoments()
        detector.update(5, {'car1': car(20), 'car2': car(10)})
        detector.update(6, {'car1': car(20), 'car2': car(23)})
        events = detector.update(6.7, {'car1': car(22), 'car2': car(26)})
        self.assertEqual(events[0]['kind'], 'overtake')
        self.assertEqual(events[0]['cars'], ['car2', 'car1'])

    def test_progress_noise_does_not_invent_an_overtake(self):
        detector = RaceMoments()
        for t, a, b in [(5, 20, 10), (6, 21, 22), (7, 23, 22), (8, 24, 24.5)]:
            detector.update(t, {'car1': car(a), 'car2': car(b)})
        self.assertEqual(detector.events, [])

    def test_a_bridge_crossing_is_not_an_overtake(self):
        detector = RaceMoments()
        detector.update(5, {'car1': car(20), 'car2': car(10)})
        second = car(23)
        second['z'] = 6
        detector.update(6, {'car1': car(20), 'car2': second})
        detector.update(7, {'car1': car(21), 'car2': second})
        self.assertEqual(detector.events, [])

    def test_real_contact_is_kept_at_low_speed_and_not_duplicated(self):
        detector = RaceMoments()
        contacts = [dict(t=5.0, cars=['car1', 'car2'], impulse=900),
                    dict(t=5.05, cars=['car2', 'car1'], impulse=1000)]
        detector.update(5.1, {'car1': car(20, v=0), 'car2': car(22, v=0)}, contacts)
        self.assertEqual(len(detector.events), 1)
        self.assertEqual(detector.events[0]['kind'], 'contact')
        self.assertEqual(detector.events[0]['impulse'], 1000)

    def test_sustained_constraint_with_a_leader_is_a_block(self):
        detector = RaceMoments()
        states = {'car1': car(10, v=5, gap=5, v_ref=35, brake=.5), 'car2': car(20, v=4)}
        detector.update(5, states)
        events = detector.update(6.1, states)
        self.assertEqual(events[0]['kind'], 'block')
        self.assertEqual(events[0]['cars'], ['car1', 'car2'])


if __name__ == '__main__':
    unittest.main()
