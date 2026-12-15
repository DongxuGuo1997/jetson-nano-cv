"""Web dashboard: live video, stats, device telemetry, controls, and the
assistant (typed or spoken requests).

Meant for running headless on the Jetson — open http://<jetson-ip>:<port>
from any browser on the same network. Set `web_password` in config.yaml to
require a login (HTTP Basic: any user name, that password); without it,
anyone who can reach the port can watch the stream and change settings.
The password travels unencrypted over plain HTTP, so it keeps casual
visitors out but is not protection on a hostile network.
"""

import hmac
import json
import logging
import os
import threading
import time
from collections import deque

import cv2

_PAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")
HISTORY_SECONDS = 900   # one sample per second kept in memory
JPEG_QUALITY = 78


class Dashboard:
    def __init__(self, port=8080, runtime=None, telemetry=None, info=None, events=(),
                 password=None, vlm=None, assistant=None, voice=None, workload=None):
        self.port = port
        self._workload = workload if workload is not None and workload.available else None
        self._vlm = vlm
        self._assistant = assistant
        self._voice = voice
        self._password = str(password) if password else None
        self._runtime = runtime
        self._telemetry = telemetry
        self._info = dict(info or {})
        self._started = time.time()
        self._cond = threading.Condition()
        self._frame = None
        self._jpeg = None
        self._stats = {}
        self._viewers = 0
        self._camera = True
        self._history = deque(maxlen=HISTORY_SECONDS)   # (unix ts, people, occupancy)
        self._events = deque(events, maxlen=30)         # newest first

    # --- called from the main loop -------------------------------------
    def publish(self, frame, stats):
        """Hand over the annotated frame; JPEG-encodes only while someone watches."""
        jpeg = None
        if self._viewers > 0:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            jpeg = buf.tobytes() if ok else None
        with self._cond:
            self._frame = frame
            self._stats = dict(stats)
            if jpeg is not None:
                self._jpeg = jpeg
                self._cond.notify_all()

    def new_day(self):
        """Midnight: the activity log is per day, like the totals."""
        with self._cond:
            self._events.clear()

    def set_camera(self, connected):
        """Called when the camera drops out or comes back."""
        with self._cond:
            self._camera = bool(connected)
            if not connected and self._stats:
                self._stats.update(people=0, fps=0.0)
                self._stats.pop("zone", None)       # nobody can be seen in it
                self._stats.pop("hands", None)

    def sample(self, people, occupancy):
        with self._cond:
            self._history.append((round(time.time(), 1), people, occupancy))

    def add_event(self, event):
        with self._cond:
            self._events.appendleft(event)

    def caption(self, event, text):
        """Attach the language model's description to a logged event. Kept
        in memory for the dashboard only; never written to the database."""
        with self._cond:
            event["caption"] = text
            event["caption_ts"] = time.time()

    def clear(self):
        with self._cond:
            self._history.clear()
            self._events.clear()

    # --- web side --------------------------------------------------------
    def _frames(self, pack):
        """Yields every new frame, wrapped by pack(jpeg), for one viewer."""
        with self._cond:
            self._viewers += 1
        try:
            while True:
                with self._cond:
                    self._cond.wait(timeout=5)
                    jpeg = self._jpeg
                if jpeg is None:
                    continue
                yield pack(jpeg)
        finally:
            with self._cond:
                self._viewers -= 1

    def _state(self):
        settings = self._runtime.get()[0] if self._runtime else {}
        telemetry = self._telemetry.snapshot() if self._telemetry else {}
        gpu = self._workload.gpu_pct() if self._workload else None
        if gpu is not None:         # a steadier reading than tegrastats's, see workload.py
            telemetry["gpu_pct"] = gpu
        with self._cond:
            return {
                "now": time.time(),
                "uptime_s": round(time.time() - self._started),
                "camera": self._camera,
                "stats": dict(self._stats),
                "history": list(self._history),
                "events": [dict(e) for e in self._events],
                "settings": settings,
                "telemetry": telemetry,
                "info": self._info,
                "vlm": self._vlm.state() if self._vlm else None,
                "assistant": ({"recent": self._assistant.recent()}
                              if self._assistant else None),
                "voice": self._voice.state() if self._voice else None,
                "workload": self._workload is not None,     # the page then reads /api/workload
            }

    def start(self):
        from flask import Flask, Response, request

        app = Flask(__name__)
        logging.getLogger("werkzeug").setLevel(logging.WARNING)

        def as_json(payload, status=200):
            return Response(json.dumps(payload), status=status,
                            mimetype="application/json")

        @app.before_request
        def require_login():
            if self._password is None:
                return None
            auth = request.authorization
            given = (auth.password or "") if auth else ""
            if hmac.compare_digest(given.encode(), self._password.encode()):
                return None
            return Response("Login required", status=401, headers={
                "WWW-Authenticate": 'Basic realm="People counter", charset="UTF-8"'})

        @app.route("/")
        def index():
            with open(_PAGE_PATH, encoding="utf-8") as f:
                return Response(f.read(), mimetype="text/html")

        @app.route("/stream")
        def stream():
            """MJPEG, for video players and other tools."""
            return Response(
                self._frames(lambda jpeg: b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                             + jpeg + b"\r\n"),
                mimetype="multipart/x-mixed-replace; boundary=frame")

        @app.route("/video")
        def video():
            """The same frames for the dashboard page, which draws them itself:
            a plain byte stream, each frame as a 4-byte length (big-endian)
            followed by the JPEG. Not MJPEG, because Safari takes an MJPEG
            response apart itself and the page's script never sees the frames."""
            return Response(
                self._frames(lambda jpeg: len(jpeg).to_bytes(4, "big") + jpeg),
                mimetype="application/octet-stream",
                headers={"Cache-Control": "no-store"})

        @app.route("/snapshot.jpg")
        def snapshot():
            with self._cond:
                frame = self._frame
            if frame is None:
                return Response("no frame yet", status=503)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            return Response(buf.tobytes(), mimetype="image/jpeg")

        @app.route("/stats")          # kept for scripts that poll the old endpoint
        def stats():
            with self._cond:
                return as_json(self._stats)

        @app.route("/api/state")
        def state():
            return as_json(self._state())

        @app.route("/api/workload")
        def workload():
            """What each model costs the board, for the "Inside the board"
            panel: memory per model, when each worked in the last minute,
            and the board's power, GPU and processor load (see workload.py)."""
            if self._workload is None:
                return as_json({"error": "not available on this machine"}, 404)
            payload = self._workload.snapshot()
            with self._cond:
                fps = self._stats.get("fps", 0) if self._camera else 0
            payload["models"]["vision"]["fps"] = fps
            return as_json(payload)

        @app.route("/api/settings", methods=["POST"])
        def settings():
            if self._runtime is None:
                return as_json({"error": "settings are read-only"}, 409)
            applied = self._runtime.update(request.get_json(silent=True))
            if not applied:
                return as_json({"error": "no valid settings in request"}, 400)
            return as_json({"applied": applied, "settings": self._runtime.get()[0]})

        @app.route("/api/reset", methods=["POST"])
        def reset():
            if self._runtime is None:
                return as_json({"error": "reset is unavailable"}, 409)
            self._runtime.request_reset()
            return as_json({"ok": True})

        @app.route("/api/vlm", methods=["POST"])
        def vlm_switch():
            if self._vlm is None:
                return as_json({"error": "no vision-language model is configured"}, 409)
            if (request.get_json(silent=True) or {}).get("on"):
                self._vlm.start()
            else:
                self._vlm.set_rule(None)
                self._vlm.stop()
            return as_json(self._vlm.state())

        @app.route("/api/watch", methods=["POST"])
        def watch():
            """Set the plain-English rule the language model keeps checking
            the picture against, e.g. {"rule": "someone is holding a cup"}.
            An empty rule stops the watching."""
            if self._vlm is None:
                return as_json({"error": "no vision-language model is configured"}, 409)
            self._vlm.set_rule((request.get_json(silent=True) or {}).get("rule"))
            return as_json(self._vlm.state())

        @app.route("/api/ask/stream", methods=["POST"])
        def ask_stream():
            """Same as /api/ask, but the answer arrives as it is generated:
            one JSON object per line ({"delta": ...}, then a final object
            with "done" or "error")."""
            if self._vlm is None:
                return as_json({"error": "no vision-language model is configured"}, 409)
            question = (request.get_json(silent=True) or {}).get("question")
            return as_lines(self._vlm.ask_stream(question))

        @app.route("/api/ask", methods=["POST"])
        def ask():
            if self._vlm is None:
                return as_json({"error": "no vision-language model is configured"}, 409)
            question = (request.get_json(silent=True) or {}).get("question")
            result = self._vlm.ask(question)      # blocks for a few seconds
            return as_json(result, 200 if "answer" in result else 409)

        def as_lines(parts):
            """A reply that arrives piece by piece: one JSON object per line.
            On a Jetson one more line follows the last piece, {"peak_w": ...}:
            the most power the board drew while it worked on the request."""
            def lines():
                started = time.time()
                for part in parts:
                    yield json.dumps(part) + "\n"
                peak = self._workload.peak_power(started, wait=True) if self._workload else None
                if peak is not None:
                    yield json.dumps({"peak_w": peak}) + "\n"
            return Response(lines(),
                            mimetype="application/x-ndjson",
                            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

        @app.route("/api/assistant", methods=["POST"])
        def assistant():
            """A request in plain English, e.g. {"text": "How many people came
            in today?"} or {"text": "Turn on privacy blur"}. The reply arrives
            as lines: {"understood": ...}, {"delta": ...} pieces of a streamed
            answer, then a final object with "done" or "error"."""
            if self._assistant is None:
                return as_json({"error": "no language model is configured"}, 409)
            text = (request.get_json(silent=True) or {}).get("text")
            with self._cond:
                stats = dict(self._stats)
            return as_lines(self._assistant.handle(text, stats))

        @app.route("/api/voice/start", methods=["POST"])
        def voice_start():
            """The talk button went down: the board starts recording from
            its microphone (10 seconds at most)."""
            if self._voice is None:
                return as_json({"error": "voice is not configured"}, 409)
            result = self._voice.start_recording()
            return as_json(result, 200 if result.get("ok") else 409)

        @app.route("/api/voice/stop", methods=["POST"])
        def voice_stop():
            """The talk button came up: the recording is turned into text and
            handled like a typed request. Same lines as /api/assistant, with
            {"heard": ...} first and {"audio": url} last (the spoken answer)."""
            if self._voice is None or self._assistant is None:
                return as_json({"error": "voice is not configured"}, 409)
            with self._cond:
                stats = dict(self._stats)
            return as_lines(self._voice.converse(self._assistant, stats))

        @app.route("/api/voice/audio/<int:number>")
        def voice_audio(number):
            audio = self._voice.audio(number) if self._voice else None
            if audio is None:
                return Response("no such audio", status=404)
            return Response(audio, mimetype="audio/wav", headers={"Cache-Control": "no-store"})

        thread = threading.Thread(
            target=lambda: app.run(host="0.0.0.0", port=self.port,
                                   threaded=True, use_reloader=False),
            daemon=True,
        )
        thread.start()
        print(f"[web] dashboard on http://0.0.0.0:{self.port}")
