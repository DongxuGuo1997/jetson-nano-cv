"""Video source handling: USB camera, video file, or network stream."""

import os
import threading
import time

import cv2


class LatestFrameReader:
    """Drains a live source on a background thread and hands out only the
    newest frame, so a consumer slower than the stream never builds up a
    backlog (which shows as ever-growing latency)."""

    def __init__(self, cap):
        self._cap = cap
        self._cond = threading.Condition()
        self._frame = None
        self._fresh = False
        self._alive = True
        self._stop = False
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self):
        while not self._stop:
            ok, frame = self._cap.read()
            with self._cond:
                if ok:
                    self._frame = frame
                    self._fresh = True
                else:
                    self._alive = False
                self._cond.notify_all()
            if not ok:
                return

    def read(self):
        with self._cond:
            self._cond.wait_for(lambda: self._fresh or not self._alive, timeout=5)
            if not self._fresh:
                return False, None
            self._fresh = False
            return True, self._frame

    def release(self):
        self._stop = True
        self._thread.join(timeout=2)
        self._cap.release()


def open_source(cfg):
    """Open the configured video source.

    Returns (capture, is_file); is_file lets the main loop rewind a video
    file when it reaches the end instead of exiting.
    """
    source = cfg.get("source", 0)
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
        # Logitech UVC cams default to uncompressed YUYV, which caps out
        # around 5 FPS at 720p over USB 2.0 — forcing MJPG restores 30 FPS.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.get("width", 1280))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.get("height", 720))
        cap.set(cv2.CAP_PROP_FPS, cfg.get("fps", 30))
        # Do NOT set CAP_PROP_BUFFERSIZE=1 here: with a single V4L2 buffer the
        # camera has nowhere to put the next frame while this one is being
        # decoded, so it drops every other frame (15 FPS instead of 30).
        # LatestFrameReader already keeps latency low by draining the queue.
        is_file = False
    elif "://" in source:
        # network stream, e.g. tcp://0.0.0.0:8090?listen=1 pushed from
        # Windows ffmpeg (see scripts/stream_from_windows.sh); opening can
        # race the sender or a lingering TIME_WAIT socket, so retry
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                              "fflags;nobuffer|flags;low_delay")
        for attempt in range(5):
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if cap.isOpened():
                break
            print(f"stream not ready (attempt {attempt + 1}/5), retrying...")
            time.sleep(3)
        is_file = False
    else:
        cap = cv2.VideoCapture(source)
        is_file = True

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source!r}")
    if not is_file:
        cap = LatestFrameReader(cap)
    return cap, is_file
