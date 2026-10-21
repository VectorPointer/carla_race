"""Offline selection and source-time alignment of the edited speed display."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_highlights import select_highlights, event_shots
from race_video_hud import speed_hud, finish_filter


class VideoEditTests(unittest.TestCase):
    def test_finish_duel_keeps_speeds_without_revealing_positions(self):
        meta=dict(cars=[dict(name='car1',model='vehicle.ford.mustang'),dict(name='car2',model='vehicle.tesla.model3')],
                  speed_samples=[dict(t=5,speeds={'car1':155,'car2':156})],samples=[])
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'duel.ass'
            speed_hud(meta,5,1,output,positions=False)
            content=output.read_text()
        self.assertIn('FINISH DUEL',content)
        self.assertIn('155',content)
        self.assertNotIn('P1 ',content)
        self.assertNotIn('P2 ',content)

    def test_finish_flash_uses_physical_crossing_frame_when_available(self):
        meta=dict(args={'countdown':5},cars=[dict(name='car1',finish=100,finish_film_time=104.85)])
        self.assertIn('between(t,0.750,1.700)',finish_filter(meta,104,2))

    def race_recording(self):
        cars = [dict(name='car1', finish=65), dict(name='car2', finish=110), dict(name='car3', finish=111)]
        samples = []
        for t in range(4, 113):
            states = [dict(car='car1', speed=150, s=t * 40, curvature=.005, x=t * 40, y=0,
                           finished=65 if t >= 68 else None, dnf=False),
                      dict(car='car2', speed=145, s=t * 40 - 8, curvature=.005, x=t * 40 - 8, y=0,
                           finished=None, dnf=False),
                      dict(car='car3', speed=143, s=t * 40 - 18, curvature=.005, x=t * 40 - 18, y=0,
                           finished=None, dnf=False)]
            samples.append(dict(t=t, cars=states, duel=None))
        return dict(duration=116, args={'countdown': 3}, cars=cars, samples=samples,
                    events=[dict(kind='contact', t=9, cars=['car1', 'car2'], impulse=4000)])

    def test_edit_contains_racing_throughout_the_run(self):
        meta = self.race_recording()
        cuts = select_highlights(meta)
        footage = [c for c in cuts if c['shot'] == 'race_footage']
        self.assertEqual({c['phase'] for c in footage}, {0, 1, 2})
        self.assertGreaterEqual(sum(c['duration'] for c in footage), 16)
        self.assertLessEqual(sum(c['duration'] for c in cuts), 55)
        self.assertTrue(any(c['shot'] == 'contact' for c in cuts))

    def test_trailing_pair_has_footage_after_first_car_finishes(self):
        cuts = select_highlights(self.race_recording())
        self.assertTrue(any(c['shot'] == 'race_footage' and c['camera'] in ('car2','car3') and c['source'] > 68 for c in cuts))
        self.assertFalse(any(c['shot'] == 'race_footage' and c['camera'] == 'car1' and c['source'] > 68 for c in cuts))

    def test_editor_refuses_isolated_cars_instead_of_padding(self):
        meta = dict(duration=30, args={}, samples=[dict(t=5, cars=[], duel=None)], cars=[])
        with self.assertRaises(RuntimeError):
            select_highlights(meta)

    def test_fast_solo_cornering_does_not_count_as_race_action(self):
        meta = dict(duration=30, args={'countdown':3}, cars=[dict(name='car1')],
                    samples=[dict(t=t, cars=[dict(car='car1',speed=170,s=t*45,curvature=.02,
                        x=t*45,y=0,finished=None,dnf=False)],duel=None) for t in range(4,30)])
        with self.assertRaises(RuntimeError):
            select_highlights(meta)

    def test_a_close_straight_is_kept_and_short_footage_is_not_repeated(self):
        cars = [dict(car="car1", speed=95, s=100, curvature=0, x=0, y=0),
                dict(car="car2", speed=110, s=108, curvature=0, x=8, y=0)]
        meta = dict(duration=12, args={"countdown": 3}, cars=[], samples=[
            dict(t=t, cars=cars, duel=dict(cars=["car1", "car2"], gap=8)) for t in [7, 8]])
        cuts = select_highlights(meta)
        self.assertEqual(len(cuts), 1)
        self.assertTrue(cuts[0]["straight"])
        self.assertEqual(cuts[0]["duration"], 2.4)

    def test_contact_is_selected_even_at_zero_speed(self):
        meta = dict(duration=30, args={}, cars=[], samples=[],
                    events=[dict(kind="contact", t=10, cars=["car1"], impulse=3000)])
        cuts = select_highlights(meta)
        contact = next(c for c in cuts if c["shot"] == "contact")
        self.assertLess(contact["source"], 10)
        self.assertGreater(contact["source"] + contact["duration"], 10)

    def test_an_incident_uses_own_camera_when_director_was_looking_elsewhere(self):
        meta = dict(duration=30, events=[dict(kind="contact", t=10, cars=["car1", "car2"], impulse=4000)],
                    camera_samples=[dict(t=9.9, duel=dict(cars=["car3", "car4"]), finish=False),
                                    dict(t=10, duel=dict(cars=["car1", "car2"]), finish=False),
                                    dict(t=10.1, duel=dict(cars=["car1", "car2"]), finish=False)])
        self.assertEqual(event_shots(meta)[0]["camera"], "car1")

    def test_scoreboard_is_on_the_right_and_sorted_by_rank(self):
        meta = dict(cars=[dict(name="car1", model="vehicle.tesla.cybertruck"),
                         dict(name="car2", model="vehicle.dodge.charger_police_2020")],
                    speed_samples=[dict(t=5, speeds={"car1": 100, "car2": 130})],
                    samples=[dict(t=5, cars=[dict(car="car1", s=100, finished=None),
                                             dict(car="car2", s=110, finished=None)])])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "scoreboard.ass"
            speed_hud(meta, 5, 1, output)
            text = output.read_text()
        self.assertIn("RACE STANDINGS", text)
        self.assertIn("pos(918,139)", text)
        self.assertLess(text.index("P1 POLICE CHARGER"), text.index("P2 CYBERTRUCK"))
        self.assertIn("pos(918,177)", text)

    def test_finish_text_only_appears_during_crossing_and_not_in_speed_status(self):
        meta = dict(args={"countdown": 3}, cars=[dict(name="car1", finish=10)],
                    speed_samples=[dict(t=15, speeds={"car1": None})])
        self.assertEqual(finish_filter(meta, 20, 3), "")
        self.assertIn("between(t,0.900,1.850)", finish_filter(meta, 12, 3))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "speed.ass"
            speed_hud(meta, 15, 2, output)
            text = output.read_text()
        self.assertNotIn("FINISH", text)
        self.assertNotIn("META", text)
        self.assertIn("--", text)

    def test_standings_use_source_progress_and_keep_finish_order(self):
        meta = dict(cars=[dict(name="car1"), dict(name="car2"), dict(name="car3")],
                    speed_samples=[dict(t=10, speeds={"car1": 100, "car2": 110, "car3": None})],
                    samples=[dict(t=10, cars=[dict(car="car1", s=200, finished=None),
                                              dict(car="car2", s=210, finished=None),
                                              dict(car="car3", s=100, finished=8)])])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "speed.ass"
            speed_hud(meta, 10, 1, output)
            text = output.read_text()
        self.assertIn("P3 CAR 1", text)
        self.assertIn("P2 CAR 2", text)
        self.assertIn("P1 CAR 3", text)

    def test_speed_display_uses_the_correct_source_sample_after_a_cut(self):
        meta = dict(cars=[dict(name="car1", model="vehicle.audi.tt")], speed_samples=[
            dict(t=9.9, speeds={"car1": 80}), dict(t=10.1, speeds={"car1": 99})])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "speed.ass"
            speed_hud(meta, 10, .3, output)
            text = output.read_text()
        self.assertIn("0:00:00.00,0:00:00.10", text)
        self.assertIn("} 80", text)
        self.assertIn("0:00:00.10,0:00:00.30", text)
        self.assertIn("} 99", text)


if __name__ == "__main__":
    unittest.main()
