import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_race_take import pack_quality


class WholeFieldTests(unittest.TestCase):
    def quality(self, progress):
        return pack_quality(dict(args=dict(countdown=5),cars=[1,2,3,4],samples=[dict(t=20,cars=[
            dict(s=s,speed=120,finished=None,dnf=False) for s in progress])]))

    def test_two_close_pairs_are_not_a_compact_field(self):
        q=self.quality([0,10,200,210])
        self.assertEqual(q['compact_field_fraction'],0)
        self.assertEqual(q['separated_pairs_fraction'],1)
        self.assertEqual(q['median_field_span_m'],210)

    def test_four_nearby_cars_are_compact(self):
        q=self.quality([0,10,20,35])
        self.assertEqual(q['compact_field_fraction'],1)
        self.assertEqual(q['separated_pairs_fraction'],0)


if __name__ == '__main__':
    unittest.main()
