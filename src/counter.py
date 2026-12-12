"""Line-crossing counter for entrance mode."""


class LineCounter:
    """Counts tracked objects crossing a line given in normalized coords.

    For each track we record which side of the line its reference point is
    on (sign of the 2D cross product against the line direction); a sign
    change between updates is a crossing. Crossing onto the positive side
    counts as "in" unless swap_direction inverts it.
    """

    def __init__(self, line, swap_direction=False, stale_after=90, margin=0.02):
        (self.x1, self.y1), (self.x2, self.y2) = line
        self.swap = swap_direction
        self.stale_after = stale_after
        self.margin = margin  # dead band around the line, as a fraction of the frame
        self.entered = 0
        self.exited = 0
        self._sides = {}      # track_id -> last non-zero side (-1 or 1)
        self._last_seen = {}  # track_id -> frame index
        self._frame = 0

    @property
    def occupancy(self):
        return max(0, self.entered - self.exited)

    def _side(self, x, y):
        dx, dy = self.x2 - self.x1, self.y2 - self.y1
        # signed distance from the line; inside the dead band counts as "on
        # the line", so a box jittering next to it cannot rack up crossings
        dist = (dx * (y - self.y1) - dy * (x - self.x1)) / max((dx * dx + dy * dy) ** 0.5, 1e-9)
        return 1 if dist > self.margin else -1 if dist < -self.margin else 0

    def update(self, track_id, x, y):
        """Feed one normalized point for a track; returns "in", "out" or None."""
        self._last_seen[track_id] = self._frame
        side = self._side(x, y)
        if side == 0:  # on the line or within the dead band; wait
            return None
        prev = self._sides.get(track_id)
        self._sides[track_id] = side
        if prev is None or prev == side:
            return None
        went_in = (side > 0) != self.swap
        if went_in:
            self.entered += 1
            return "in"
        self.exited += 1
        return "out"

    def next_frame(self):
        """Advance the frame counter and drop tracks unseen for a while.

        Without this, a track ID reused hours later would inherit the old
        track's side and could produce a phantom crossing.
        """
        self._frame += 1
        if self._frame % self.stale_after:
            return
        cutoff = self._frame - self.stale_after
        for tid in [t for t, f in self._last_seen.items() if f < cutoff]:
            del self._last_seen[tid]
            self._sides.pop(tid, None)
