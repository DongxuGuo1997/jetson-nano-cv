"""Restricted zone: an area of the picture that raises an alert while
someone stands in it (their foot point, the bottom-centre of their box,
is inside the outline)."""


def contains(polygon, x, y):
    """True if point (x, y) lies inside `polygon`, a list of (x, y) corners."""
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


class ZoneWatch:
    """Tracks who is inside the zone. A person counts as inside after
    `enter_frames` frames in a row in the outline and as gone after
    `leave_frames` frames out of it, so a box jittering on the edge does not
    fire repeatedly. Tracks that vanish while inside count as having left."""

    def __init__(self, polygon, enter_frames=5, leave_frames=15, stale_after=45):
        self.polygon = [(float(x), float(y)) for x, y in polygon]
        self.enter_frames = enter_frames
        self.leave_frames = leave_frames
        self.stale_after = stale_after
        self.inside = {}        # track id -> time (the caller's clock) they entered
        self._pending = {}      # track id -> frames in a row on the other side
        self._seen = {}         # track id -> frame index last seen
        self._frame = 0

    @property
    def count(self):
        return len(self.inside)

    def longest(self, now):
        """Seconds the longest-staying person has been inside (0 if empty)."""
        return max((now - t for t in self.inside.values()), default=0.0)

    def update(self, track_id, x, y, now):
        """Feed one person's foot point in 0-1 coordinates. Returns None,
        ("enter", 0.0) or ("leave", seconds they were inside)."""
        self._seen[track_id] = self._frame
        is_in, was_in = contains(self.polygon, x, y), track_id in self.inside
        if is_in == was_in:
            self._pending.pop(track_id, None)
            return None
        n = self._pending.get(track_id, 0) + 1
        if n < (self.enter_frames if is_in else self.leave_frames):
            self._pending[track_id] = n
            return None
        self._pending.pop(track_id, None)
        if is_in:
            self.inside[track_id] = now
            return ("enter", 0.0)
        return ("leave", now - self.inside.pop(track_id))

    def next_frame(self, now):
        """Call once per frame after the updates. Returns (track id,
        seconds inside) for people who disappeared while in the zone."""
        self._frame += 1
        gone = []
        if self._frame % 15 == 0:
            cutoff = self._frame - self.stale_after
            for tid in [t for t, f in self._seen.items() if f < cutoff]:
                del self._seen[tid]
                self._pending.pop(tid, None)
                if tid in self.inside:
                    gone.append((tid, now - self.inside.pop(tid)))
        return gone
