"""Show of hands (src/hands.py)."""

import unittest

from src.hands import HandCounter, raised_wrists

JOINT = {"nose": 0, "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
         "l_wrist": 9, "r_wrist": 10}


def person(unsure=(), **joints):
    """The 17 body joints of one person as the pose model gives them
    (x, y, confidence), with the named ones visible. y grows downwards."""
    points = [[0.0, 0.0, 0.0] for _ in range(17)]
    for name, (x, y) in joints.items():
        points[JOINT[name]] = [x, y, 0.3 if name in unsure else 0.9]
    return points


UP = person(nose=(100, 100), l_wrist=(70, 60), l_elbow=(75, 90))
DOWN = person(nose=(100, 100), l_wrist=(70, 200), l_elbow=(75, 160))


class RaisedWrists(unittest.TestCase):
    def test_a_wrist_above_the_nose_is_raised(self):
        self.assertEqual(raised_wrists(UP), [(70, 60)])

    def test_both_hands(self):
        both = person(nose=(100, 100), l_wrist=(70, 60), r_wrist=(130, 50))
        self.assertEqual(raised_wrists(both), [(70, 60), (130, 50)])

    def test_a_hand_on_the_chin_is_not(self):
        self.assertEqual(raised_wrists(person(nose=(100, 100), l_wrist=(100, 115))), [])

    def test_an_arm_hanging_down_is_not(self):
        self.assertEqual(raised_wrists(DOWN), [])

    def test_a_forearm_pointing_down_is_not(self):
        elbow_above_wrist = person(nose=(100, 100), l_wrist=(70, 90), l_elbow=(75, 80))
        self.assertEqual(raised_wrists(elbow_above_wrist), [])

    def test_facing_away_it_goes_by_the_shoulders(self):
        back = dict(l_shoulder=(80, 150), r_shoulder=(120, 150))    # 40 wide: the limit is y 130
        self.assertEqual(raised_wrists(person(l_wrist=(70, 120), **back)), [(70, 120)])
        self.assertEqual(raised_wrists(person(l_wrist=(70, 140), **back)), [])

    def test_a_wrist_the_model_is_unsure_of_does_not_count(self):
        self.assertEqual(raised_wrists(person(unsure=("l_wrist",), nose=(100, 100), l_wrist=(70, 60))), [])

    def test_nothing_to_go_by(self):
        self.assertEqual(raised_wrists(person(l_wrist=(70, 60))), [])
        self.assertEqual(raised_wrists(person()), [])


class Steadied(unittest.TestCase):
    PEOPLE = [(7, 0, 0, 10, 10)]        # track number and box

    def frames(self, counter, joints, n):
        return [counter.update(self.PEOPLE, [joints])[0] for _ in range(n)]

    def test_counts_after_four_frames_up(self):
        counter = HandCounter(on_frames=4, off_frames=12)
        self.assertEqual(self.frames(counter, UP, 3), [None] * 3)
        self.assertEqual(self.frames(counter, UP, 1), [[(70, 60)]])

    def test_a_flicker_up_does_not_count(self):
        counter = HandCounter(on_frames=4, off_frames=12)
        for _ in range(5):
            self.assertEqual(self.frames(counter, UP, 3) + self.frames(counter, DOWN, 1), [None] * 4)

    def test_stays_counted_while_the_hand_is_briefly_lost(self):
        counter = HandCounter(on_frames=4, off_frames=12)
        self.frames(counter, UP, 4)
        self.assertEqual(self.frames(counter, DOWN, 11), [[]] * 11)    # counted, no wrist to mark
        self.assertEqual(self.frames(counter, DOWN, 1), [None])

    def test_people_without_a_track_number_or_joints(self):
        counter = HandCounter()
        self.assertEqual(counter.update([(None, 0, 0, 10, 10)], [UP]), [None])
        self.assertEqual(counter.update(self.PEOPLE, None), [None])
        self.assertEqual(counter.update([], None), [])

    def test_a_reused_track_number_starts_with_the_hand_down(self):
        counter = HandCounter(on_frames=4, off_frames=12, stale_after=90)
        self.frames(counter, UP, 4)
        for _ in range(200):                # that person left
            counter.update([], None)
        self.assertEqual(self.frames(counter, DOWN, 1), [None])


if __name__ == "__main__":
    unittest.main()
