"""Show of hands: which people in view have a hand raised, worked out from
the pose model's body joints."""

# COCO joint numbers
NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 0, 5, 6, 7, 8, 9, 10
KPT_CONF = 0.5


def raised_wrists(joints):
    """The wrists of one person that are clearly raised, as (x, y) pixel points.

    `joints` is that person's (17, 3) array of x, y, confidence. A wrist
    counts when it is higher than the nose; if the nose is not visible
    (person facing away), when it is above the shoulders by half the
    shoulder width. A hand on the chin or an arm on a desk does not count.
    """
    def seen(j):
        return joints[j][2] >= KPT_CONF

    if seen(NOSE):
        limit = joints[NOSE][1]
    elif seen(L_SHOULDER) and seen(R_SHOULDER):
        width = abs(joints[L_SHOULDER][0] - joints[R_SHOULDER][0])
        limit = min(joints[L_SHOULDER][1], joints[R_SHOULDER][1]) - 0.5 * width
    else:
        return []
    wrists = []
    for wrist, elbow in ((L_WRIST, L_ELBOW), (R_WRIST, R_ELBOW)):
        if not seen(wrist) or joints[wrist][1] >= limit:    # y grows downwards
            continue
        if seen(elbow) and joints[wrist][1] >= joints[elbow][1]:
            continue                                        # forearm points down
        wrists.append((int(joints[wrist][0]), int(joints[wrist][1])))
    return wrists


class HandCounter:
    """Steadies the frame-by-frame answer so the count does not flicker: a
    hand counts once it has been up for `on_frames` frames in a row, and
    stops counting after `off_frames` frames down."""

    def __init__(self, on_frames=4, off_frames=12, stale_after=90):
        self.on_frames = on_frames
        self.off_frames = off_frames
        self.stale_after = stale_after
        self._up = set()        # track ids whose hand currently counts as raised
        self._pending = {}      # track id -> frames in a row disagreeing with that
        self._seen = {}         # track id -> frame index last seen
        self._frame = 0

    def update(self, people, keypoints):
        """Call once per frame. Returns one entry per person in `people`:
        None if their hand does not count as raised, else the list of their
        raised wrist points (empty while a raised hand is briefly lost)."""
        self._frame += 1
        result = []
        for i, (tid, *_box) in enumerate(people):
            if tid is None or keypoints is None:
                result.append(None)
                continue
            self._seen[tid] = self._frame
            wrists = raised_wrists(keypoints[i])
            up_now, was_up = bool(wrists), tid in self._up
            if up_now == was_up:
                self._pending.pop(tid, None)
            else:
                n = self._pending.get(tid, 0) + 1
                if n >= (self.on_frames if up_now else self.off_frames):
                    self._pending.pop(tid, None)
                    (self._up.add if up_now else self._up.discard)(tid)
                else:
                    self._pending[tid] = n
            result.append(wrists if tid in self._up else None)
        if self._frame % 30 == 0:
            cutoff = self._frame - self.stale_after
            for tid in [t for t, f in self._seen.items() if f < cutoff]:
                del self._seen[tid]
                self._pending.pop(tid, None)
                self._up.discard(tid)
        return result
