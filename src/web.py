"""Minimal web dashboard: MJPEG live stream + JSON stats.

Meant for running headless on the Jetson — open http://<jetson-ip>:<port>
from any browser on the office network.
"""

import json
import logging
import threading

import cv2

_PAGE = """<!doctype html>
<title>Office Person Counter</title>
<style>
  body { font-family: system-ui, sans-serif; background: #111; color: #eee;
         margin: 0; text-align: center; }
  h1 { font-size: 1.2rem; padding: 0.8rem 0 0; }
  img { max-width: 96vw; border-radius: 8px; margin-top: 0.5rem; }
  #stats { font-size: 1.1rem; padding: 0.6rem; color: #8f8; }
</style>
<h1>Office Person Counter</h1>
<div id="stats">connecting...</div>
<img src="/stream">
<script>
  setInterval(async () => {
    const s = await (await fetch('/stats')).json();
    document.getElementById('stats').textContent =
      Object.entries(s).map(([k, v]) => `${k}: ${v}`).join('   |   ');
  }, 1000);
</script>
"""


class Dashboard:
    def __init__(self, port=8080):
        self.port = port
        self._jpeg = None
        self._stats = {}
        self._cond = threading.Condition()

    def publish(self, frame, stats):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._stats = dict(stats)
            self._cond.notify_all()

    def _frames(self):
        while True:
            with self._cond:
                self._cond.wait(timeout=5)
                jpeg = self._jpeg
            if jpeg is None:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")

    def start(self):
        from flask import Flask, Response

        app = Flask(__name__)
        logging.getLogger("werkzeug").setLevel(logging.WARNING)

        @app.route("/")
        def index():
            return _PAGE

        @app.route("/stream")
        def stream():
            return Response(self._frames(),
                            mimetype="multipart/x-mixed-replace; boundary=frame")

        @app.route("/stats")
        def stats():
            with self._cond:
                return Response(json.dumps(self._stats),
                                mimetype="application/json")

        thread = threading.Thread(
            target=lambda: app.run(host="0.0.0.0", port=self.port,
                                   threaded=True, use_reloader=False),
            daemon=True,
        )
        thread.start()
        print(f"[web] dashboard on http://0.0.0.0:{self.port}")
