"""The line-crossing counter (src/counter.py)."""

import unittest

from src.counter import LineCounter

LINE = ((0.5, 0.0), (0.5, 1.0))     # down the middle; "in" is from right to left
RIGHT, LEFT = 0.7, 0.3


def walk(counter, track, xs):
    """One point per frame for one person. Returns what was counted, as
    (frame number, "in" or "out")."""
    counted = []
    for frame, x in enumerate(xs):
        what = counter.update(track, x, 0.5)
        counter.next_frame()
        if what:
            counted.append((frame, what))
    return counted


class Crossing(unittest.TestCase):
    def test_counted_once_the_person_has_stayed_across(self):
        counter = LineCounter(LINE, confirm_frames=8)
        counted = walk(counter, 1, [RIGHT] * 3 + [LEFT] * 20)
        self.assertEqual(counted, [(10, "in")])     # the 8th frame on the new side
        self.assertEqual((counter.entered, counter.exited, counter.occupancy), (1, 0, 1))

    def test_the_other_way_is_out(self):
        counter = LineCounter(LINE)
        self.assertEqual([what for _, what in walk(counter, 1, [LEFT] * 3 + [RIGHT] * 20)], ["out"])
        self.assertEqual((counter.entered, counter.exited), (0, 1))

    def test_swap_direction_turns_in_and_out_around(self):
        counter = LineCounter(LINE, swap_direction=True)
        self.assertEqual([what for _, what in walk(counter, 1, [RIGHT] * 3 + [LEFT] * 20)], ["out"])

    def test_reaching_over_the_line_and_back_counts_nothing(self):
        counter = LineCounter(LINE, confirm_frames=8)
        self.assertEqual(walk(counter, 1, [RIGHT] * 3 + [LEFT] * 7 + [RIGHT] * 10), [])
        # and the frames from that reach do not count towards a later crossing
        self.assertEqual(walk(counter, 1, [LEFT] * 7), [])
        self.assertEqual([what for _, what in walk(counter, 1, [LEFT] * 1)], ["in"])

    def test_standing_on_the_line_counts_nothing(self):
        counter = LineCounter(LINE, margin=0.02)
        on_the_line = [0.51, 0.49, 0.505, 0.495] * 10      # all within the dead band
        self.assertEqual(walk(counter, 1, [RIGHT] * 3 + on_the_line + [RIGHT] * 3), [])

    def test_confirm_frames_1_counts_at_once(self):
        counter = LineCounter(LINE, confirm_frames=1)
        self.assertEqual(walk(counter, 1, [RIGHT, LEFT]), [(1, "in")])

    def test_first_sighting_is_never_a_crossing(self):
        counter = LineCounter(LINE)
        self.assertEqual(walk(counter, 1, [LEFT] * 30), [])

    def test_people_are_counted_separately(self):
        counter = LineCounter(LINE, confirm_frames=2)
        for x1, x2 in [(RIGHT, LEFT)] * 2 + [(LEFT, RIGHT)] * 4:
            counter.update(1, x1, 0.5)
            counter.update(2, x2, 0.5)
            counter.next_frame()
        self.assertEqual((counter.entered, counter.exited, counter.occupancy), (1, 1, 0))

    def test_occupancy_is_never_negative(self):
        counter = LineCounter(LINE)
        walk(counter, 1, [LEFT] * 3 + [RIGHT] * 20)         # someone leaves who was never seen entering
        self.assertEqual(counter.occupancy, 0)

    def test_a_reused_track_number_does_not_inherit_the_old_side(self):
        counter = LineCounter(LINE, stale_after=90)
        walk(counter, 1, [RIGHT] * 3)
        for _ in range(200):                                # that person is long gone
            counter.next_frame()
        self.assertEqual(walk(counter, 1, [LEFT] * 30), [])  # a new person given number 1


if __name__ == "__main__":
    unittest.main()
