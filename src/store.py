"""SQLite log of events, so counts survive a restart.

Only events are stored (time, track number, and what happened: went in,
went out, stepped into the restricted zone) — never images. An EventStore
is for one thread only (the main loop); count_events() can be called from
any thread.
"""

import os
import sqlite3
import time
from datetime import datetime
from urllib.parse import quote


def _midnight():
    return datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def count_events(path, direction, start, end):
    """How many `direction` events ("in", "out", "zone_in") were logged
    between two Unix times. Like today's totals, it counts nothing from
    before today's last manual reset. Opens its own read-only connection."""
    db = sqlite3.connect(f"file:{quote(os.path.abspath(path))}?mode=ro", uri=True, timeout=2)
    try:
        reset = db.execute(
            "SELECT MAX(ts) FROM events WHERE direction = 'reset' AND ts >= ?",
            (_midnight(),)).fetchone()[0]
        return db.execute(
            "SELECT COUNT(*) FROM events WHERE direction = ? AND ts > ? AND ts <= ?",
            (direction, max(start, reset or 0), end)).fetchone()[0]
    finally:
        db.close()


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
