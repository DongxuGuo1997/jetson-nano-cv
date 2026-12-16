"""The restricted zone (src/zone.py)."""

import unittest

from src.zone import ZoneWatch, contains

SQUARE = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
IN, OUT = (0.5, 0.5), (0.9, 0.5)


class Outline(unittest.TestCase):
    def test_square(self):
        self.assertTrue(contains(SQUARE, 0.5, 0.5))
        self.assertTrue(contains(SQUARE, 0.21, 0.79))
        for x, y in ((0.1, 0.5), (0.9, 0.5), (0.5, 0.1), (0.5, 0.9)):
            self.assertFalse(contains(SQUARE, x, y), (x, y))

    def test_the_notch_of_an_l_shape_is_outside(self):
        shape = [(0, 0), (1, 0), (1, 0.5), (0.5, 0.5), (0.5, 1), (0, 1)]
        self.assertTrue(contains(shape, 0.25, 0.75))
        self.assertTrue(contains(shape, 0.75, 0.25))
        self.assertFalse(contains(shape, 0.75, 0.75))


class Watching(unittest.TestCase):
    def setUp(self):
        self.zone = ZoneWatch(SQUARE, enter_frames=5, leave_frames=15, stale_after=45)
        self.now = 100.0

    def frames(self, track, point, n):
        """`n` frames with one person at `point`, 0.1 s apart. Returns what was reported."""
        reported = []
        for _ in range(n):
            what = self.zone.update(track, *point, self.now)
            if what:
                reported.append(what)
            self.zone.next_frame(self.now)
            self.now += 0.1
        return reported

    def test_inside_after_five_frames_in_a_row(self):
        self.assertEqual(self.frames(1, IN, 4), [])
        self.assertEqual(self.zone.count, 0)
        self.assertEqual(self.frames(1, IN, 1), [("enter", 0.0)])
        self.assertEqual(self.zone.count, 1)

    def test_a_box_jittering_on_the_edge_does_not_enter(self):
        for _ in range(5):
            self.assertEqual(self.frames(1, IN, 4) + self.frames(1, OUT, 1), [])
        self.assertEqual(self.zone.count, 0)

    def test_gone_after_fifteen_frames_out_with_the_time_spent(self):
        self.frames(1, IN, 5)
        entered = self.now - 0.1
        self.frames(1, IN, 20)
        self.assertAlmostEqual(self.zone.longest(self.now), self.now - entered)
        self.assertEqual(self.frames(1, OUT, 14), [])
        self.assertEqual(self.zone.count, 1)                 # a step outside does not end the stay
        (what, seconds), = self.frames(1, OUT, 1)
        self.assertEqual(what, "leave")
        self.assertAlmostEqual(seconds, self.now - 0.1 - entered)
        self.assertEqual((self.zone.count, self.zone.longest(self.now)), (0, 0.0))

    def test_someone_who_vanishes_inside_counts_as_having_left(self):
        self.frames(1, IN, 5)
        entered = self.now - 0.1
        gone = []
        for _ in range(80):                                  # the tracker lost them
            gone += self.zone.next_frame(self.now)
            self.now += 0.1
        self.assertEqual([track for track, _ in gone], [1])
        self.assertGreater(gone[0][1], 4.5)
        self.assertLess(gone[0][1], self.now - entered)
        self.assertEqual(self.zone.count, 0)

    def test_two_people(self):
        for _ in range(5):
            self.zone.update(1, *IN, self.now)
            self.zone.update(2, *OUT, self.now)
            self.zone.next_frame(self.now)
        self.assertEqual(list(self.zone.inside), [1])


if __name__ == "__main__":
    unittest.main()
