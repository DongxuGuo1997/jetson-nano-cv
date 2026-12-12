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
        # An unplugged camera can leave the drain thread blocked inside
        # read() for several seconds. Releasing the capture under it can
        # crash OpenCV, so if it does not finish, leave the capture to it.
        self._thread.join(timeout=12)
        if not self._thread.is_alive():
            self._cap.release()


class ReconnectingSource:
    """A live source that survives the camera being unplugged.

    When the source stops delivering frames it is closed, and read() then
    returns (False, None) while it tries to reopen the source every
    `retry_s` seconds. `connected` tells the caller which state it is in.
    The source may also be missing at start; it is picked up when it appears.
    """

    def __init__(self, opener, retry_s=2.0, describe="video source"):
        self._opener = opener          # () -> LatestFrameReader; raises RuntimeError
        self._retry_s = retry_s
        self._describe = describe
        self._reader = None
        self._next_try = 0.0
        self.connected = False
        self._try_open(first=True)

    def _try_open(self, first=False):
        self._next_try = time.monotonic() + self._retry_s
        try:
            self._reader = self._opener()
        except RuntimeError as e:
            if first:
                print(f"{e}; retrying every {self._retry_s:g} s until it appears")
            return False
        self.connected = True
        if not first:
            print(f"{self._describe} reconnected")
        return True

    def read(self):
        if self._reader is not None:
            ok, frame = self._reader.read()
            if ok:
                return True, frame
            print(f"{self._describe} stopped delivering frames; reconnecting...")
            self.connected = False
            reader, self._reader = self._reader, None
            reader.release()
            self._next_try = time.monotonic() + self._retry_s   # let USB settle
            return False, None
        wait = self._next_try - time.monotonic()
        if wait > 0:
            time.sleep(min(wait, 0.25))     # pace the caller's retry loop
            return False, None
        if not self._try_open():
            return False, None
        return self._reader.read()

    def release(self):
        if self._reader is not None:
            self._reader.release()
            self._reader = None


def _open_live(cfg, source):
    """Open a camera index or network stream; raises RuntimeError if it fails."""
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
    else:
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
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {source!r}")
    return cap


def open_source(cfg):
    """Open the configured video source.

    Returns (capture, is_file). A video file is a plain cv2.VideoCapture and
    is_file lets the main loop rewind it at the end. A camera or network
    stream is a ReconnectingSource: its read() returns (False, None) while
    the source is away and it reconnects by itself.
    """
    source = cfg.get("source", 0)
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if isinstance(source, str) and "://" not in source:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source!r}")
        return cap, True

    describe = f"camera {source}" if isinstance(source, int) else "video stream"
    live = ReconnectingSource(lambda: LatestFrameReader(_open_live(cfg, source)),
                              describe=describe)
    return live, False
