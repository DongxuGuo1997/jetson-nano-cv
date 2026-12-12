"""Settings the dashboard can change while the counter is running."""

import threading

MODES = ("entrance", "count")
BOOLS = ("privacy", "heatmap", "trails", "skeleton", "narrate", "swap_direction")


def _valid_line(line):
    try:
        (x1, y1), (x2, y2) = line
        pts = [float(v) for v in (x1, y1, x2, y2)]
    except (TypeError, ValueError):
        return None
    if not all(0.0 <= v <= 1.0 for v in pts):
        return None
    if abs(pts[0] - pts[2]) + abs(pts[1] - pts[3]) < 0.05:  # too short to be a line
        return None
    return [[pts[0], pts[1]], [pts[2], pts[3]]]


class Runtime:
    def __init__(self, cfg):
        self._lock = threading.Lock()
        self._version = 0
        self._reset = False
        self._s = {
            "mode": cfg.get("mode", "entrance"),
            "line": cfg.get("line", [[0.5, 0.05], [0.5, 0.95]]),
            "swap_direction": bool(cfg.get("swap_direction", False)),
            "privacy": bool(cfg.get("privacy", False)),
            "heatmap": bool(cfg.get("heatmap", False)),
            "trails": bool(cfg.get("trails", True)),
            "skeleton": bool(cfg.get("skeleton", True)),
            "narrate": bool(cfg.get("narrate", True)),
            # fixed at start (not changeable from the dashboard)
            "confirm_frames": int(cfg.get("confirm_frames", 8)),
        }

    def get(self):
        """Returns (settings copy, version); version bumps on every change."""
        with self._lock:
            return dict(self._s), self._version

    def update(self, changes):
        """Apply the valid entries of `changes`; returns the names applied."""
        applied = []
        with self._lock:
            for key, value in (changes or {}).items():
                if key == "mode" and value in MODES:
                    self._s[key] = value
                elif key in BOOLS and isinstance(value, bool):
                    self._s[key] = value
                elif key == "line" and (line := _valid_line(value)):
                    self._s[key] = line
                else:
                    continue
                applied.append(key)
            if applied:
                self._version += 1
        return applied

    def request_reset(self):
        with self._lock:
            self._reset = True

    def take_reset(self):
        with self._lock:
            pending, self._reset = self._reset, False
            return pending
