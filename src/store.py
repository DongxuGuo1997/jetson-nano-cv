"""SQLite log of line crossings, so counts survive a restart.

Only crossing events are stored (time, track number, direction) — never
images. Use from one thread only (the main loop).
"""

import os
import sqlite3
import time
from datetime import datetime


def _midnight():
    return datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


class EventStore:
    def __init__(self, path="data/counter.db"):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS events ("
            " ts REAL NOT NULL, track_id INTEGER, direction TEXT NOT NULL,"
            " occupancy INTEGER NOT NULL)")
        self._db.commit()

    def add(self, track_id, direction, occupancy, ts=None):
        ts = time.time() if ts is None else ts
        self._db.execute("INSERT INTO events VALUES (?, ?, ?, ?)",
                         (ts, track_id, direction, occupancy))
        self._db.commit()
        return {"ts": ts, "id": track_id, "dir": direction, "occ": occupancy}

    def reset(self):
        """Mark a manual reset; today's totals count only what comes after."""
        self.add(None, "reset", 0)

    def _day_start(self):
        """Midnight, or today's last manual reset if there was one."""
        start = _midnight()
        row = self._db.execute(
            "SELECT MAX(ts) FROM events WHERE direction = 'reset' AND ts >= ?",
            (start,)).fetchone()
        return start if row[0] is None else row[0]

    def totals_today(self):
        """(entered, exited) since midnight or the last reset, whichever is later."""
        start = self._day_start()
        counts = dict(self._db.execute(
            "SELECT direction, COUNT(*) FROM events WHERE ts > ?"
            " AND direction IN ('in', 'out') GROUP BY direction", (start,)).fetchall())
        return counts.get("in", 0), counts.get("out", 0)

    def recent(self, n=30):
        rows = self._db.execute(
            "SELECT ts, track_id, direction, occupancy FROM events"
            " WHERE direction IN ('in', 'out') AND ts > ? ORDER BY ts DESC LIMIT ?",
            (self._day_start(), n)).fetchall()
        return [{"ts": ts, "id": tid, "dir": d, "occ": occ} for ts, tid, d, occ in rows]

    def close(self):
        self._db.close()
