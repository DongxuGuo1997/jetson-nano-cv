"""Everything drawn on the video: boxes, trails, heatmap, privacy blur, line."""

from collections import deque

import cv2
import numpy as np

# BGR, one per track (picked by track number) — the dashboard's chart palette
TRACK_COLORS = [(237, 140, 51), (36, 102, 231), (136, 168, 0), (5, 142, 210),
                (139, 77, 226), (35, 172, 10), (239, 135, 152)]
WHITE = (240, 240, 240)
LINE = (60, 220, 240)
ZONE = (61, 60, 220)      # the dashboard's alert red
HAND = (35, 172, 10)      # the dashboard's "good" green

# COCO 17-joint skeleton: pairs of joint indices to connect
LIMBS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
HEAD_JOINTS = (1, 2, 3, 4)   # eyes and ears: skipped, the nose stands in for the head
KPT_CONF = 0.5

HEAT_W, HEAT_H = 96, 54
HEAT_DECAY = 0.9985     # per frame; a spot fades to half in ~15 s at 30 fps
TRAIL_LEN = 45
TRAIL_STALE = 30        # frames without a sighting before a trail is dropped


def _color(tid):
    return WHITE if tid is None else TRACK_COLORS[tid % len(TRACK_COLORS)]


class Overlay:
    def __init__(self):
        self._heat = np.zeros((HEAT_H, HEAT_W), np.float32)
        self._trails = {}     # track_id -> deque of (x, y) pixel points
        self._seen = {}       # track_id -> frame index last seen
        self._frame = 0

    def clear(self):
        self._heat[:] = 0
        self._trails.clear()
        self._seen.clear()

    def update(self, people, w, h):
        """Record this frame's foot points; call once per frame, before render."""
        self._frame += 1
        self._heat *= HEAT_DECAY
        for tid, x1, y1, x2, y2 in people:
            fx, fy = (x1 + x2) // 2, y2
            gx = min(HEAT_W - 1, max(0, fx * HEAT_W // w))
            gy = min(HEAT_H - 1, max(0, fy * HEAT_H // h))
            self._heat[gy, gx] += 1.0
            if tid is not None:
                self._trails.setdefault(tid, deque(maxlen=TRAIL_LEN)).append((fx, fy))
                self._seen[tid] = self._frame
        if self._frame % TRAIL_STALE == 0:
            cutoff = self._frame - TRAIL_STALE
            for tid in [t for t, f in self._seen.items() if f < cutoff]:
                del self._seen[tid]
                self._trails.pop(tid, None)

    def render(self, frame, people, settings, counter=None, keypoints=None,
               raised=None, zone=None, now=0.0):
        """Draw everything on `frame`. `raised` is HandCounter.update()'s
        result for these people (or None when show of hands is off); `zone`
        is the active ZoneWatch (or None) and `now` its clock."""
        h, w = frame.shape[:2]
        if settings.get("privacy"):
            self._pixelate(frame, people, w, h)
        if settings.get("heatmap"):
            self._draw_heat(frame, w, h)
        if settings.get("trails"):
            for tid, pts in self._trails.items():
                if len(pts) > 1:
                    cv2.polylines(frame, [np.array(pts, np.int32)], False,
                                  _color(tid), 2, cv2.LINE_AA)
        if zone is not None:
            self._draw_zone(frame, zone, w, h)
        if counter is not None:
            self._draw_line(frame, counter, w, h)
        skeleton = keypoints is not None and settings.get("skeleton", True)
        for i, (tid, x1, y1, x2, y2) in enumerate(people):
            in_zone = zone is not None and tid in zone.inside
            hand_up = raised is not None and raised[i] is not None
            color = ZONE if in_zone else _color(tid)
            if skeleton:
                self._draw_skeleton(frame, keypoints[i], color)
            if in_zone:
                self._draw_box(frame, tid, x1, y1, x2, y2, color,
                               f"IN ZONE {int(now - zone.inside[tid])}s")
            elif hand_up:
                self._draw_box(frame, tid, x1, y1, x2, y2, color, "HAND UP", HAND)
            else:
                self._draw_box(frame, tid, x1, y1, x2, y2, color)
            if hand_up:
                for point in raised[i]:
                    cv2.circle(frame, point, 18, HAND, 4, cv2.LINE_AA)
                    cv2.circle(frame, point, 7, WHITE, -1, cv2.LINE_AA)
            if zone is not None:        # the point that is tested against the zone
                foot = ((x1 + x2) // 2, min(y2, h - 4))
                cv2.circle(frame, foot, 7, WHITE, -1, cv2.LINE_AA)
                cv2.circle(frame, foot, 7, color, 3, cv2.LINE_AA)

    @staticmethod
    def _draw_zone(frame, zone, w, h):
        pts = np.array([(int(x * w), int(y * h)) for x, y in zone.polygon], np.int32)
        occupied = zone.count > 0
        x0, y0 = max(int(pts[:, 0].min()), 0), max(int(pts[:, 1].min()), 0)
        x1, y1 = min(int(pts[:, 0].max()) + 1, w), min(int(pts[:, 1].max()) + 1, h)
        if x1 > x0 and y1 > y0:         # tint only the zone's own rectangle
            area = frame[y0:y1, x0:x1]
            tint = area.copy()
            cv2.fillPoly(tint, [pts - np.array([x0, y0], np.int32)], ZONE)
            alpha = 0.4 if occupied else 0.15
            cv2.addWeighted(tint, alpha, area, 1 - alpha, 0, dst=area)
        cv2.polylines(frame, [pts], True, ZONE, 5 if occupied else 2, cv2.LINE_AA)
        label = "RESTRICTED ZONE"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        # label just inside the zone's upper-left corner
        corner = min(sorted(pts.tolist(), key=lambda p: p[1])[:2])
        lx = max(0, min(corner[0] + 8, w - tw - 12))
        ly = max(0, min(corner[1] + 8, h - th - 12))
        cv2.rectangle(frame, (lx, ly), (lx + tw + 10, ly + th + 10), ZONE, -1)
        cv2.putText(frame, label, (lx + 5, ly + th + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_skeleton(frame, joints, color):
        ok = joints[:, 2] >= KPT_CONF
        pts = joints[:, :2].astype(int)
        for a, b in LIMBS:
            if ok[a] and ok[b]:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 3, cv2.LINE_AA)
        for j in range(len(pts)):
            if ok[j] and j not in HEAD_JOINTS:
                cv2.circle(frame, tuple(pts[j]), 5, WHITE, -1, cv2.LINE_AA)
                cv2.circle(frame, tuple(pts[j]), 5, color, 2, cv2.LINE_AA)

    @staticmethod
    def _pixelate(frame, people, w, h):
        for _, x1, y1, x2, y2 in people:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 8 or bh < 8:
                continue
            roi = frame[y1:y2, x1:x2]
            small = cv2.resize(roi, (max(1, bw // 28), max(1, bh // 28)),
                               interpolation=cv2.INTER_LINEAR)
            frame[y1:y2, x1:x2] = cv2.resize(small, (bw, bh),
                                             interpolation=cv2.INTER_NEAREST)

    def _draw_heat(self, frame, w, h):
        peak = float(self._heat.max())
        if peak <= 0:
            return
        blurred = cv2.GaussianBlur(self._heat, (0, 0), 2.0)
        norm = np.clip(blurred / max(float(blurred.max()), 1e-6) * 255, 0, 255)
        # inferno starts at black, so adding it leaves cold areas untouched
        colored = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_INFERNO)
        colored = cv2.resize(colored, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(frame, 0.75, colored, 0.85, 0, dst=frame)

    @staticmethod
    def _draw_line(frame, counter, w, h):
        p1 = (int(counter.x1 * w), int(counter.y1 * h))
        p2 = (int(counter.x2 * w), int(counter.y2 * h))
        cv2.line(frame, p1, p2, LINE, 2, cv2.LINE_AA)
        # arrow on the side that counts as "in" (positive cross product)
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        nx, ny = -dy / length, dx / length
        if counter.swap:
            nx, ny = -nx, -ny
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        tip = (int(mid[0] + nx * 70), int(mid[1] + ny * 70))
        cv2.arrowedLine(frame, mid, tip, LINE, 2, cv2.LINE_AA, tipLength=0.3)
        label = (int(tip[0] + nx * 26) - 12, int(tip[1] + ny * 26) + 8)
        cv2.putText(frame, "IN", label,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, LINE, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_box(frame, tid, x1, y1, x2, y2, color, tag=None, tag_color=None):
        """Corner brackets plus a label: the track number, or `tag` if given."""
        c = max(10, min(x2 - x1, y2 - y1) // 5)   # corner bracket length
        for (cx, cy), (sx, sy) in (((x1, y1), (1, 1)), ((x2, y1), (-1, 1)),
                                   ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))):
            cv2.line(frame, (cx, cy), (cx + sx * c, cy), color, 3, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + sy * c), color, 3, cv2.LINE_AA)
        if tid is None and tag is None:
            return
        label = tag or f"#{tid}"
        fill = tag_color or color
        ink = WHITE if fill == ZONE else (20, 20, 20)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(0, y1 - th - 10)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 10, top + th + 8), fill, -1)
        cv2.putText(frame, label, (x1 + 5, top + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 2, cv2.LINE_AA)
