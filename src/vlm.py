"""'Ask the camera': a small vision-language model answering questions about
the current frame, running on the same device through llama.cpp. The same
model sorts typed and spoken requests for the assistant (assistant.py).

The counter owns a `llama-server` child process. It is started only when
someone switches the feature on in the dashboard (the model takes ~3 GB of
the Jetson's shared memory) and stopped again after a period without
questions. Frames are sent to it over localhost and never stored.

Settings used for llama-server follow NVIDIA's guidance for the Orin's
shared CPU/GPU memory (unified-memory allocation, no auto-fit, no prompt
cache); without them llama.cpp is known to fail with NvMap errors.
"""

import base64
import json
import os
import queue
import subprocess
import threading
import time
import urllib.error
import urllib.request

import cv2

try:
    from src.workload import working
except ImportError:  # run directly as `python src/app.py`
    from workload import working

SYSTEM_PROMPT = (
    "You are looking at one frame from a live camera. Answer the question "
    "about what is visible, briefly and factually, in one or two sentences. "
    "Describe activities and objects; never guess who a person is.")
# Deliberately says nothing about doors or direction: a small model repeats
# whatever the prompt presupposes ("...entering through a doorway"). The
# fixed opening words are there because the model otherwise ignores the
# request not to state gender ("A woman is...").
NARRATE_PROMPT = (
    'In one short sentence that begins with the words "The person", say what '
    "the main person in this image is doing and what, if anything, they are "
    "holding. Mention only what is clearly visible. Never mention their "
    "face, age or gender; call them only \"the person\" or \"they\".")
NARRATE_MAX_TOKENS = 40
# Watch rule: the model is asked the same yes/no question about the picture
# over and over. A reduced frame keeps each check to well under a second on
# the Orin Nano (a full frame takes about 2.5 s).
WATCH_SYSTEM_PROMPT = "You monitor a live camera. Reply with exactly one word: yes or no."
WATCH_WIDTH = 640
WATCH_PAUSE_S = 2.0      # between checks: questions and narrations get a turn,
                         # and the counter keeps most of the GPU
WATCH_REFIRE_S = 15      # the same rule is logged at most this often
MAX_RULE_CHARS = 120
LOAD_TIMEOUT_S = 180
LOW_MEMORY_MB = 450      # below this, restart the model instead of answering
MAX_QUESTION_CHARS = 300


def _available_mb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def _child_setup():
    """Runs in the child before exec: make it the first process the kernel
    kills if memory runs out (rather than the counter).

    Deliberately no PR_SET_PDEATHSIG: that fires when the *thread* that
    started the child ends, which here is a short-lived loader thread. The
    counter stops the child itself on exit, and systemd cleans up the rest.
    """
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("900")
    except OSError:
        pass


class VLM:
    def __init__(self, cfg):
        expand = lambda p: os.path.expanduser(str(p))
        self.server = expand(cfg["server"])
        self.model = expand(cfg["model"])
        self.mmproj = expand(cfg["mmproj"])
        self.port = int(cfg.get("port", 8090))
        self.ctx_size = int(cfg.get("ctx_size", 4096))
        self.max_tokens = int(cfg.get("max_tokens", 120))
        self.idle_s = float(cfg.get("idle_minutes", 10)) * 60
        # load the model when the counter starts (app.py does it), not only
        # when someone switches it on in the dashboard
        self.autostart = bool(cfg.get("autostart", True))
        self.log_path = expand(cfg.get("log", "data/vlm.log"))
        self.name = os.path.basename(self.model).removesuffix(".gguf")

        self._lock = threading.Lock()          # guards the fields below
        self._busy = threading.Lock()          # one question at a time
        self._proc = None
        self._status = "off"                   # off | loading | ready | error
        self._error = None
        self._frame = None
        self._last_used = 0.0
        self._last = None                      # last question/answer for the dashboard
        self._jobs = queue.Queue(maxsize=3)    # pending event narrations
        self._rule = None                      # the watch rule and its latest result
        self.on_alert = None                   # called with the rule text when it turns true
        self.workload = None                   # set by app.py: is told whenever the model works
        threading.Thread(target=self._watch, daemon=True).start()
        threading.Thread(target=self._narrator, daemon=True).start()
        threading.Thread(target=self._rule_watcher, daemon=True).start()

    @staticmethod
    def from_config(cfg):
        """A VLM if the config has a usable `vlm:` block, else None."""
        block = cfg.get("vlm")
        if not block or not block.get("enabled", True):
            return None
        for key in ("server", "model", "mmproj"):
            path = os.path.expanduser(str(block.get(key, "")))
            if not os.path.isfile(path):
                print(f"[vlm] disabled: {key} not found at {path!r}")
                return None
        return VLM(block)

    # --- lifecycle -------------------------------------------------------
    @property
    def wants_frames(self):
        return self._status in ("loading", "ready")

    def set_frame(self, frame):
        self._frame = frame

    def state(self):
        with self._lock:
            return {"status": self._status, "error": self._error,
                    "model": self.name, "last": self._last,
                    "watch": dict(self._rule) if self._rule else None}

    def pid(self):
        """The model server's process id, or None while it is not running."""
        with self._lock:
            proc = self._proc
        return proc.pid if proc is not None and proc.poll() is None else None

    def start(self):
        with self._lock:
            if self._status in ("loading", "ready"):
                return
            self._status, self._error = "loading", None
            self._last_used = time.monotonic()
        threading.Thread(target=self._launch, daemon=True).start()

    def stop(self, status="off", error=None):
        with self._lock:
            proc, self._proc = self._proc, None
            self._status, self._error = status, error
            self._frame = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _launch(self):
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        env = dict(os.environ, GGML_CUDA_ENABLE_UNIFIED_MEMORY="1")
        cmd = [self.server, "-m", self.model, "--mmproj", self.mmproj, "-ngl", "99",
               "--ctx-size", str(self.ctx_size), "--fit", "off", "--cache-ram", "0",
               "--parallel", "1", "--host", "127.0.0.1", "--port", str(self.port)]
        try:
            with open(self.log_path, "w") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                        env=env, preexec_fn=_child_setup)
        except OSError as e:
            return self.stop("error", f"could not start the model server: {e}")
        with self._lock:
            self._proc = proc
        deadline = time.monotonic() + LOAD_TIMEOUT_S
        while time.monotonic() < deadline:
            with self._lock:
                if self._proc is not proc:      # switched off while loading
                    return
            if proc.poll() is not None:
                return self.stop("error", "the model server exited while loading "
                                          f"(see {self.log_path})")
            if self._healthy():
                with self._lock:
                    if self._proc is proc:      # not stopped meanwhile
                        self._status = "ready"
                        self._last_used = time.monotonic()
                return
            time.sleep(1)
        self.stop("error", "the model took too long to load")

    def _healthy(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                return json.load(r).get("status") == "ok"
        except (OSError, ValueError):
            return False

    def _watch(self):
        """Stop the model after a quiet period; notice if it died."""
        while True:
            time.sleep(10)
            with self._lock:
                proc, status, idle = self._proc, self._status, time.monotonic() - self._last_used
            if status != "ready":
                continue
            if proc is None or proc.poll() is not None:
                self.stop("error", "the model server stopped unexpectedly")
            elif idle > self.idle_s and not self._busy.locked():
                self.stop()

    # --- asking ----------------------------------------------------------
    def ask(self, question):
        """Answer `question` about the newest frame. Returns a dict with
        either `answer` and `seconds`, or `error`."""
        question = " ".join(str(question or "").split())[:MAX_QUESTION_CHARS]
        if not question:
            return {"error": "Type a question first."}
        if self._status != "ready":
            return {"error": "The model is not ready yet."}
        # a narration may be in progress; a person's question waits for it
        if not self._busy.acquire(timeout=12):
            return {"error": "Still answering the previous question."}
        try:
            if self._reload_if_low_memory():
                return {"error": "Memory was running low, so the model is "
                                 "reloading. Ask again in about 30 seconds."}
            frame = self._frame
            if frame is None:
                return {"error": "No camera frame yet."}
            try:
                answer, seconds = self._complete(frame, question, self.max_tokens)
            except RuntimeError as e:
                return {"error": str(e)}
            result = {"question": question, "answer": answer,
                      "seconds": seconds, "ts": time.time()}
            with self._lock:
                self._last = result
            return result
        finally:
            self._busy.release()

    def ask_stream(self, question):
        """Like ask(), but yields the answer as it is generated: dicts with
        `delta` (a piece of text), then one final dict with `done` plus the
        full `answer` and `seconds`, or with `error`."""
        question = " ".join(str(question or "").split())[:MAX_QUESTION_CHARS]
        if not question:
            yield {"error": "Type a question first."}
            return
        if self._status != "ready":
            yield {"error": "The model is not ready yet."}
            return
        if not self._busy.acquire(timeout=12):
            yield {"error": "Still answering the previous question."}
            return
        try:        # also runs if the browser goes away mid-answer
            if self._reload_if_low_memory():
                yield {"error": "Memory was running low, so the model is "
                                "reloading. Ask again in about 30 seconds."}
                return
            frame = self._frame
            if frame is None:
                yield {"error": "No camera frame yet."}
                return
            started, first, parts = time.monotonic(), None, []
            try:
                for piece in self._request(frame, question, self.max_tokens, stream=True):
                    if first is None:
                        first = round(time.monotonic() - started, 1)
                    parts.append(piece)
                    yield {"delta": piece}
            except RuntimeError as e:
                yield {"error": str(e)}
                return
            result = {"question": question, "answer": "".join(parts).strip(),
                      "seconds": round(time.monotonic() - started, 1),
                      "first_word_s": first, "ts": time.time()}
            with self._lock:
                self._last = result
            yield dict(result, done=True)
        finally:
            self._busy.release()

    def text(self, system, user, schema=None, max_tokens=60):
        """A request without a picture, for the assistant (assistant.py).
        Returns the reply text; raises RuntimeError with a readable message."""
        if self._status != "ready":
            raise RuntimeError("The model is not ready yet.")
        if not self._busy.acquire(timeout=12):
            raise RuntimeError("Still answering the previous question.")
        try:
            return "".join(self._request(None, user, max_tokens, stream=False, system=system,
                                         temperature=0, schema=schema)).strip()
        finally:
            self._busy.release()

    def note(self, result):
        """Remember an exchange (question, answer, seconds, ts) as the last
        one, which the dashboard shows."""
        with self._lock:
            self._last = dict(result)

    def _reload_if_low_memory(self):
        free = _available_mb()
        if free is None or free >= LOW_MEMORY_MB:
            return False
        self.stop()
        self.start()
        return True

    def _complete(self, image, question, max_tokens, **options):
        """One request to the model. Returns (text, seconds); raises
        RuntimeError with a readable message. Caller holds self._busy."""
        started = time.monotonic()
        text = "".join(self._request(image, question, max_tokens, stream=False,
                                     **options)).strip()
        return text, round(time.monotonic() - started, 1)

    def _request(self, image, question, max_tokens, stream,
                 system=SYSTEM_PROMPT, temperature=0.2, schema=None):
        """Send one question to llama-server, with `image` unless it is None,
        and yield the reply text: in pieces as they are generated if
        `stream`, else in one piece. `schema` (a JSON schema) forces the
        reply into that shape. Raises RuntimeError with a readable message.
        Caller holds self._busy."""
        content = [{"type": "text", "text": question}]
        if image is not None:
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("Could not read the camera frame.")
            content.insert(0, {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(buf).decode()}})
        body = {"max_tokens": max_tokens, "temperature": temperature, "stream": stream, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content}]}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "reply", "strict": True, "schema": schema}}
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps(body).encode(), {"Content-Type": "application/json"})
        with working(self.workload, "language", "text" if image is None else "picture"):
            try:
                with urllib.request.urlopen(request, timeout=90) as r:
                    if not stream:
                        yield json.load(r)["choices"][0]["message"]["content"]
                    else:
                        for raw in r:       # server-sent events: "data: {json}" lines
                            line = raw.decode("utf-8", "replace").strip()
                            if not line.startswith("data:"):
                                continue
                            payload = line[5:].strip()
                            if payload == "[DONE]":
                                break
                            choices = json.loads(payload).get("choices") or [{}]
                            piece = (choices[0].get("delta") or {}).get("content")
                            if piece:
                                yield piece
            except (OSError, ValueError, KeyError, IndexError) as e:
                raise RuntimeError(f"The model did not answer ({e}).") from e
            finally:
                with self._lock:
                    self._last_used = time.monotonic()

    # --- narrating door events -------------------------------------------
    def narrate(self, frame, box, direction, on_done):
        """Queue a one-line description of the person in `box` (x1, y1, x2,
        y2) who just went "in" or "out". `frame` must be the clean frame;
        the crop is copied now; the direction is not told to the model (the
        dashboard shows it). `on_done(text)` runs on a worker thread.
        Returns False if the model is not ready or the queue is full."""
        if self._status != "ready":
            return False
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        px, py = int((x2 - x1) * 0.2), int((y2 - y1) * 0.1)
        x1, y1, x2, y2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
        crop = frame[y1:y2, x1:x2] if (x2 - x1 >= 64 and y2 - y1 >= 64) else frame
        try:
            self._jobs.put_nowait((crop.copy(), direction, on_done))
        except queue.Full:
            return False
        return True

    def _narrator(self):
        while True:
            crop, direction, on_done = self._jobs.get()
            if self._status != "ready":
                continue
            with self._busy:
                if self._reload_if_low_memory():
                    continue
                try:
                    text, _ = self._complete(crop, NARRATE_PROMPT, NARRATE_MAX_TOKENS)
                except RuntimeError:
                    continue
            try:
                on_done(text)
            except Exception as e:      # never let a callback kill the worker
                print(f"[vlm] narration callback failed: {e}")

    # --- watching for a plain-English rule ---------------------------------
    def set_rule(self, rule):
        """Keep checking the picture against `rule`, a statement in plain
        English such as "someone is holding a cup". While it is true the
        dashboard shows an alert; `on_alert` is called when it turns true.
        An empty rule stops the watching. The model stays loaded for as
        long as a rule is set."""
        rule = " ".join(str(rule or "").split())[:MAX_RULE_CHARS]
        with self._lock:
            self._rule = {"rule": rule, "active": False, "since": None,
                          "answer": None, "checked": None, "seconds": None,
                          "checks": 0} if rule else None

    def _rule_watcher(self):
        current, misses, last_fired = None, 0, 0.0
        while True:
            time.sleep(WATCH_PAUSE_S)
            with self._lock:
                watch = self._rule
            if watch is not current:                     # a new rule starts afresh
                current, misses, last_fired = watch, 0, 0.0
            frame = self._frame
            if (watch is None or frame is None or self._status != "ready"
                    or not self._jobs.empty()):          # narrations go first
                continue
            if not self._busy.acquire(timeout=0.2):      # so do people's questions
                continue
            try:
                if self._reload_if_low_memory():
                    continue
                h, w = frame.shape[:2]
                if w > WATCH_WIDTH:
                    frame = cv2.resize(frame, (WATCH_WIDTH, round(h * WATCH_WIDTH / w)),
                                       interpolation=cv2.INTER_AREA)
                question = (f'Is this true in the image right now: "{watch["rule"]}"? '
                            "Answer yes or no.")
                try:
                    text, seconds = self._complete(frame, question, 3,
                                                   system=WATCH_SYSTEM_PROMPT, temperature=0)
                except RuntimeError:
                    continue
            finally:
                self._busy.release()
            word = text.lower().lstrip(" \"'")
            answer = "yes" if word.startswith("yes") else "no" if word.startswith("no") else "unclear"
            fire = False
            with self._lock:
                if self._rule is not watch:              # changed or cleared meanwhile
                    continue
                watch.update(answer=answer, checked=time.time(), seconds=seconds,
                             checks=watch["checks"] + 1)
                if answer == "yes":
                    misses = 0
                    if not watch["active"]:
                        watch["active"], watch["since"] = True, time.time()
                        fire = time.monotonic() - last_fired >= WATCH_REFIRE_S
                elif watch["active"]:
                    misses += 1
                    if misses >= 2:                      # one stray "no" does not end it
                        watch["active"], watch["since"] = False, None
            if fire and self.on_alert:
                last_fired = time.monotonic()
                try:
                    self.on_alert(watch["rule"])
                except Exception as e:      # never let a callback kill the watcher
                    print(f"[vlm] alert callback failed: {e}")
