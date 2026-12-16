"""Talking to the counter: speech in, speech out, all on the device.

Hold the dashboard's talk button and speak. The board records from its own
microphone (the USB camera has one), a small Whisper model turns the speech
into text (whisper.cpp's `whisper-server`), the assistant (assistant.py)
works out and carries out the request, and a Piper voice reads the answer,
which the browser plays. No audio leaves the device and none is stored: a
recording stays in memory until it has been turned into text.

The microphone is the board's, not the browser's, because browsers allow
microphone access only on pages served over HTTPS, and the dashboard is
plain HTTP.

The speech models are loaded together with the language model, which the
assistant needs anyway, and unloaded with it. Both run on the CPU; the GPU
stays with the counter and the language model.
"""

import json
import os
import re
import select
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from array import array
from io import BytesIO

try:
    from src.vlm import _child_setup
    from src.workload import working
except ImportError:  # run directly as `python src/app.py`
    from vlm import _child_setup
    from workload import working

RATE = 16000             # what Whisper expects
MAX_RECORD_S = 10
MIN_RECORD_S = 0.4
# A recording quieter than this is not taken as a request (see loudness()).
# Whisper makes up words for near-silence: a quiet room, at 200 to 550, came
# back as "Thank you." and "Okay.". Clear speech near the camera measured
# 5000 to 6000. `min_level` in the config overrides it.
MIN_LEVEL = 1000
# Whisper normally looks at 30 s of audio (1500 positions) however short the
# speech is. Half of that covers a spoken request and halves the time on the
# Orin Nano's CPU (4.2 s -> 2.1 s) at the same accuracy. A third (512) is
# faster still (1.4 s) but mishears more and sometimes repeats a sentence.
AUDIO_CTX = 768
STT_THREADS = 4
LOAD_TIMEOUT_S = 60
MAX_SPOKEN_CHARS = 400
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_worker.py")
# Whisper writes sounds it does not take for speech as "[BLANK_AUDIO]",
# "(keyboard clicking)", "*music*" and the like.
_NOT_SPEECH = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*")


def find_microphone():
    """ALSA name of the first USB microphone (the camera's), else "default"."""
    try:
        with open("/proc/asound/cards") as f:
            for line in f:
                m = re.match(r"\s*\d+\s+\[(\S+)\s*\]:\s+USB-Audio", line)
                if m:
                    return f"plughw:CARD={m[1]},DEV=0"
    except OSError:
        pass
    return "default"


def clean_transcript(text):
    """Whisper's output without its notes on sounds, and without a sentence
    it wrote twice in a row; "" if nothing was said."""
    text = " ".join(_NOT_SPEECH.sub(" ", str(text or "")).split())
    if not re.search(r"[A-Za-z0-9]", text):
        return ""
    kept = []
    for sentence in re.findall(r"[^.?!]+[.?!]*", text):
        sentence = sentence.strip()
        if sentence and not (kept and kept[-1].lower() == sentence.lower()):
            kept.append(sentence)
    return " ".join(kept)


def as_wav(pcm):
    """16-bit mono samples at RATE, wrapped as a WAV file in memory."""
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(pcm)
    return buffer.getvalue()


def loudness(pcm):
    """Root-mean-square level of 16-bit samples (0..32767), over the whole
    recording."""
    samples = array("h", pcm[:len(pcm) // 2 * 2])
    if not samples:
        return 0
    return round((sum(s * s for s in samples) / len(samples)) ** 0.5)


class _Recording:
    """One press of the talk button: `arecord` writing raw samples to a pipe."""

    def __init__(self, device):
        self.started = time.monotonic()
        self.proc = subprocess.Popen(
            ["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", str(RATE), "-c", "1",
             "-t", "raw", "-d", str(MAX_RECORD_S)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._chunks = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self):
        for chunk in iter(lambda: self.proc.stdout.read(4096), b""):
            self._chunks.append(chunk)

    def finish(self):
        """Stop recording. Returns (samples, complaint): the complaint is
        what arecord said if it gave up by itself (no such microphone, or
        one that is in use), else ""."""
        failed = self.proc.poll() not in (None, 0)
        if self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._reader.join(timeout=3)
        said = self.proc.stderr.read().decode("utf-8", "replace").strip()
        self.proc.stdout.close()
        self.proc.stderr.close()
        return b"".join(self._chunks), said if failed else ""


class Voice:
    def __init__(self, cfg, vlm):
        expand = lambda p: os.path.expanduser(str(p))
        self.stt_server = expand(cfg["stt_server"])
        self.stt_model = expand(cfg["stt_model"])
        self.stt_port = int(cfg.get("stt_port", 8092))
        self.tts_python = expand(cfg["tts_python"])
        self.tts_voice = expand(cfg["tts_voice"])
        self.mic = str(cfg.get("mic", "auto"))
        self.min_level = int(cfg.get("min_level", MIN_LEVEL))
        self.log_path = expand(cfg.get("log", "data/voice.log"))
        self._vlm = vlm

        self._lock = threading.Lock()          # guards the fields below
        self._status = "off"                   # off | loading | ready | error
        self._error = None
        self._stt = None                       # whisper-server
        self._tts = None                       # tts_worker.py
        self._recording = None
        self._audio = (0, None)                # the last spoken answer: (number, WAV)
        self._speaking = threading.Lock()      # one sentence at a time
        self.workload = None                   # set by app.py: is told whenever a speech model works
        threading.Thread(target=self._follow, daemon=True).start()

    @staticmethod
    def from_config(cfg, vlm):
        """A Voice if the config has a usable `voice:` block, else None."""
        block = cfg.get("voice")
        if not block or not block.get("enabled", True):
            return None
        if vlm is None:
            print("[voice] disabled: it needs the language model (the vlm: block)")
            return None
        for key in ("stt_server", "stt_model", "tts_python", "tts_voice"):
            path = os.path.expanduser(str(block.get(key, "")))
            if not os.path.isfile(path):
                print(f"[voice] disabled: {key} not found at {path!r}")
                return None
        if shutil.which("arecord") is None:
            print("[voice] disabled: arecord (alsa-utils) is not installed")
            return None
        return Voice(block, vlm)

    # --- lifecycle -------------------------------------------------------
    def state(self):
        with self._lock:
            recording = self._recording is not None and self._recording.proc.poll() is None
            return {"status": self._status, "error": self._error,
                    "recording": recording, "max_s": MAX_RECORD_S,
                    "stt": os.path.basename(self.stt_model).rsplit(".", 1)[0],
                    "tts": os.path.basename(self.tts_voice).rsplit(".", 1)[0]}

    def pid(self, which):
        """The process id of the speech-to-text server ("stt") or of the
        voice ("tts"), or None while it is not running."""
        with self._lock:
            proc = self._stt if which == "stt" else self._tts
        return proc.pid if proc is not None and proc.poll() is None else None

    def _follow(self):
        """Load the speech models when the language model is switched on,
        unload them when it goes off, and notice if one of them died."""
        while True:
            time.sleep(1)
            wanted = self._vlm.wants_frames
            with self._lock:
                status, stt, tts = self._status, self._stt, self._tts
                abandoned = self._recording
                if (abandoned is not None and abandoned.proc.poll() is not None
                        and time.monotonic() - abandoned.started > MAX_RECORD_S + 20):
                    self._recording = None      # pressed, never released: forget the audio
                else:
                    abandoned = None
            if abandoned is not None:
                abandoned.finish()
            if wanted and status == "off":
                self._launch()
            elif not wanted and status != "off":
                self.stop()
            elif status == "ready" and (stt.poll() is not None or tts.poll() is not None):
                self.stop("error", f"a speech model stopped unexpectedly (see {self.log_path})")

    def _launch(self):
        with self._lock:
            self._status, self._error = "loading", None
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        try:
            with open(self.log_path, "w") as log:
                stt = subprocess.Popen(
                    [self.stt_server, "-m", self.stt_model, "-t", str(STT_THREADS),
                     "-l", "en", "-ac", str(AUDIO_CTX), "--host", "127.0.0.1",
                     "--port", str(self.stt_port)],
                    stdout=log, stderr=subprocess.STDOUT, preexec_fn=_child_setup)
                with self._lock:
                    self._stt = stt
                tts = subprocess.Popen(
                    [self.tts_python, _WORKER, self.tts_voice],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                    preexec_fn=_child_setup)
                with self._lock:
                    self._tts = tts
        except OSError as e:
            return self.stop("error", f"could not start the speech models: {e}")
        deadline = time.monotonic() + LOAD_TIMEOUT_S
        try:
            if self._read_frame(tts, deadline) != b"":
                raise RuntimeError("unexpected reply")
        except RuntimeError:
            return self.stop("error", f"the voice did not load (see {self.log_path})")
        while not self._stt_up():
            if not self._vlm.wants_frames:      # switched off while loading
                return self.stop()
            if stt.poll() is not None or time.monotonic() > deadline:
                return self.stop("error", f"speech recognition did not load (see {self.log_path})")
            time.sleep(0.3)
        with self._lock:
            if self._stt is stt:            # not stopped meanwhile
                self._status = "ready"

    def _stt_up(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.stt_port}/", timeout=2):
                return True
        except urllib.error.HTTPError:
            return True                     # it answers, which is all we ask
        except OSError:
            return False

    def stop(self, status="off", error=None):
        with self._lock:
            procs = [self._stt, self._tts]
            recording, self._recording = self._recording, None
            self._stt = self._tts = None
            self._status, self._error = status, error
            self._audio = (self._audio[0], None)
        if recording is not None:
            recording.finish()
        for proc in procs:
            if proc is None or proc.poll() is not None:
                continue
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    # --- listening -------------------------------------------------------
    def start_recording(self):
        """The talk button was pressed. Returns {"ok": True} or {"error": ...}."""
        with self._lock:
            if self._status != "ready":
                return {"error": "Voice is not ready yet."}
            if self._recording is not None and self._recording.proc.poll() is None:
                return {"error": "Already listening."}
            device = find_microphone() if self.mic == "auto" else self.mic
            try:
                recording = _Recording(device)
            except OSError as e:
                return {"error": f"Could not start recording: {e}"}
            self._recording = recording
        time.sleep(0.15)                    # a missing or busy microphone fails at once
        if recording.proc.poll() not in (None, 0):
            _, complaint = recording.finish()
            with self._lock:
                if self._recording is recording:
                    self._recording = None
            return {"error": "The microphone could not be opened"
                             + (f" ({complaint.splitlines()[-1]})." if complaint else ".")}
        return {"ok": True, "max_s": MAX_RECORD_S}

    def stop_recording(self):
        """The talk button was released. Returns (samples, None) or (None, error)."""
        with self._lock:
            recording, self._recording = self._recording, None
        if recording is None:
            return None, "Not listening. Hold the button while you speak."
        pcm, complaint = recording.finish()
        if len(pcm) < MIN_RECORD_S * RATE * 2:
            if complaint:
                return None, f"The microphone gave no sound ({complaint.splitlines()[-1]})."
            return None, "That was too short. Hold the button while you speak."
        return pcm, None

    def transcribe(self, pcm):
        """Speech to text. Returns "" if nothing was said; raises RuntimeError."""
        boundary = uuid.uuid4().hex
        parts = []
        for name, value in (("response_format", "json"), ("temperature", "0.0")):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
                         f"\r\n\r\n{value}\r\n".encode())
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                     'filename="speech.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
                     + as_wav(pcm) + f"\r\n--{boundary}--\r\n".encode())
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.stt_port}/inference", b"".join(parts),
            {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with working(self.workload, "hearing"):
                with urllib.request.urlopen(request, timeout=60) as r:
                    reply = json.load(r)
            return clean_transcript(reply["text"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise RuntimeError(f"Speech recognition did not answer ({e}).") from e

    # --- speaking --------------------------------------------------------
    @staticmethod
    def _read_frame(proc, deadline):
        """One length-prefixed frame from the worker. Raises RuntimeError."""
        def read(n):
            data = b""
            fd = proc.stdout.fileno()
            while len(data) < n:
                wait = deadline - time.monotonic()
                if wait <= 0 or not select.select([fd], [], [], wait)[0]:
                    raise RuntimeError("timed out")
                chunk = os.read(fd, n - len(data))
                if not chunk:
                    raise RuntimeError("the worker closed its output")
                data += chunk
            return data
        return read(int.from_bytes(read(4), "big"))

    def speak(self, text):
        """Text to speech. Returns the number under which audio() serves the
        WAV, or None if it could not be spoken."""
        text = " ".join(str(text or "").split())[:MAX_SPOKEN_CHARS]
        with self._lock:
            tts = self._tts if self._status == "ready" else None
        if not text or tts is None:
            return None
        with self._speaking, working(self.workload, "voice"):
            try:
                tts.stdin.write((json.dumps({"text": text}) + "\n").encode())
                tts.stdin.flush()
                audio = self._read_frame(tts, time.monotonic() + 30)
            except (OSError, RuntimeError, ValueError):
                return None
            if not audio:
                return None
            with self._lock:
                number = self._audio[0] + 1
                self._audio = (number, audio)
            return number

    def audio(self, number):
        """The WAV made by speak(), while it is still the latest one."""
        with self._lock:
            return self._audio[1] if self._audio[0] == number else None

    # --- one spoken request, start to finish ------------------------------
    def converse(self, assistant, stats):
        """The talk button was released: turn the recording into text, let
        the assistant handle it, and speak the answer. Yields dicts for the
        page: {"heard": ...}, then the assistant's own (see Assistant.handle),
        then {"audio": url} when the spoken answer is ready."""
        started = time.monotonic()
        record = {"spoken": True}       # kept by the assistant, see Assistant.recent()
        pcm, error = self.stop_recording()
        if error:
            assistant.remember(record, text="", error=error)
            yield {"error": error}
            return
        record.update(audio_s=round(len(pcm) / (RATE * 2), 1), level=loudness(pcm))
        if record["level"] < self.min_level:
            assistant.remember(record, text="", error="too quiet")
            yield {"error": "That was too quiet to be a request. Speak up, towards the camera.",
                   "level": record["level"]}
            return
        try:
            heard = self.transcribe(pcm)
        except RuntimeError as e:
            assistant.remember(record, text="", error=str(e))
            yield {"error": str(e)}
            return
        stt_s = record["stt_s"] = round(time.monotonic() - started, 1)
        answer = None
        if not heard:
            answer = "I did not catch that."
            assistant.remember(record, text="", error="nothing heard")
            yield {"error": answer + " Hold the button, wait for “Listening”, then speak.",
                   "level": record["level"]}
        else:
            yield {"heard": heard, "stt_s": stt_s, "level": record["level"]}
            for part in assistant.handle(heard, stats, record):
                if part.get("done"):
                    answer = part.get("answer")
                    part = dict(part, stt_s=stt_s)
                yield part
        if answer:
            started = time.monotonic()
            number = self.speak(answer)
            if number is not None:
                record["tts_s"] = round(time.monotonic() - started, 1)
                yield {"audio": f"/api/voice/audio/{number}", "tts_s": record["tts_s"]}
