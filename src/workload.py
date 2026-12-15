"""What each model costs the board: memory, processor time, and when it works.

Feeds the dashboard's "Inside the board" panel, which answers three
questions about the vision model (this process), the language model,
speech-to-text and the voice (three helper processes):

- How much of the board's memory does each one hold?
- When did each one work during the last minute?
- What did the whole board draw in power, and how busy were its graphics
  processor and its processor, while they worked?

Everything is read from /proc, /sys and tegrastats (telemetry.py), so it
needs no root. Where there is no /proc (not Linux) the panel is left out.

The graphics processor's load is read about 40 times a second and averaged.
The driver's figure covers only an instant, and a look every half second or
second (which is what tegrastats takes) lands on the same moment of each
camera frame for seconds on end: measured on this board, a steady 36% then
reads anything from 5% to 70%.

Memory is the one figure that cannot be read exactly. For a model that runs
on the graphics processor, Linux has no trustworthy figure per process: the
driver's own table needs root, and the process's ordinary figure is wrong
both ways on a Jetson (one tool leaves the graphics memory out, another
counts part of it twice; measured: 0.7 and 2.8 GB for a model that took
2.1 GB). So such a model is measured the only way left: by how much the
board's memory in use rose while it loaded, less what the other models
account for. After that, its figure follows the changes in the process's own
memory. It is an estimate and the dashboard says so. Whatever it gets wrong
ends up in the "system" share, never in another model's.
"""

import glob
import os
import threading
import time
from collections import deque
from contextlib import contextmanager

PERIOD_S = 0.5          # the board is read this often
GPU_EVERY_S = 0.023     # the graphics processor's load: often, and out of step with 30 frames a second
GPU_LOAD_FILES = ("/sys/devices/platform/gpu.0/load", "/sys/devices/gpu.0/load",
                  "/sys/devices/platform/bus@0/*.gpu/load")     # in tenths of a percent
WINDOW_S = 60           # what the panel shows
KEEP_S = WINDOW_S + 15  # what is kept
SETTLE_S = 3            # a model's memory is watched this long after it reports ready
STUCK_S = 180           # a job still open after this long is taken as finished
ON_GPU = ("vision", "language")      # the models on the graphics processor: measured by the rise

try:
    _TICKS = os.sysconf("SC_CLK_TCK")
except (AttributeError, ValueError, OSError):
    _TICKS = 100


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def _fields(text):
    """{"MemTotal": 7599424, ...} from the "Name:   123 kB" lines of
    /proc/meminfo or /proc/<pid>/status."""
    out = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        value = rest.split()
        if value and value[0].isdigit():
            out[name.strip()] = int(value[0])
    return out


def parse_memory(text):
    """(total, available) in MB from /proc/meminfo, or None. "Available" is
    Linux's own estimate of what a new program could still get: free memory
    plus file cache it can drop."""
    f = _fields(text)
    if "MemTotal" not in f or "MemAvailable" not in f:
        return None
    return f["MemTotal"] / 1024, f["MemAvailable"] / 1024


def parse_own_memory(text):
    """MB of memory that is one process's own and cannot be dropped, from
    /proc/<pid>/status. The files it has mapped (libraries, a model file)
    are left out: Linux can drop and re-read those, and counts them as
    available."""
    f = _fields(text)
    return (f.get("RssAnon", 0) + f.get("RssShmem", 0)) / 1024


def parse_cpu(text):
    """(busy, total) processor time in ticks, all cores together, from the
    first line of /proc/stat. None if the line is not there."""
    first = text.split("\n", 1)[0].split()
    if len(first) < 5 or first[0] != "cpu":
        return None
    ticks = [int(v) for v in first[1:9]]
    idle = ticks[3] + (ticks[4] if len(ticks) > 4 else 0)       # idle + iowait
    return sum(ticks) - idle, sum(ticks)


def parse_process_cpu(text):
    """Processor time one process has used so far, in ticks, from
    /proc/<pid>/stat. None if the text is not such a line."""
    rest = text.rpartition(")")[2].split()      # the name may contain spaces
    try:
        return int(rest[11]) + int(rest[12])    # utime + stime
    except (IndexError, ValueError):
        return None


@contextmanager
def working(workload, key, kind=""):
    """Record that the model `key` is at work for the length of the block.
    `workload` may be None, so callers need no check of their own."""
    job = workload.begin(key, kind) if workload is not None else None
    try:
        yield
    finally:
        if job is not None:
            workload.end(job)


class Workload:
    def __init__(self, telemetry=None):
        self._telemetry = telemetry
        self._lock = threading.Lock()           # guards everything below
        self._tracked = {}      # key -> {"pid": callable, "loading": callable}
        self._samples = deque()     # (unix time, power W, GPU %, processor %)
        self._jobs = deque()        # [key, kind, started, ended or None]
        self._pids = {}             # key -> process id at the last reading
        self._own = {}              # key -> MB of the process's own memory
        self._cores = {}            # key -> processor cores it keeps busy
        # for the models on the graphics processor:
        self._before = {}           # key -> the board just before it loaded: (MB in use, MB of the other models)
        self._measured = {}         # key -> MB it holds, while it is being measured
        self._settle_at = {}        # key -> when the measuring ends (unix time)
        self._settled = {}          # key -> (MB it held, own memory) when the measuring ended
        self._last_cpu = None       # (busy, total) ticks of the whole board
        self._last_process_cpu = {}     # key -> (pid, ticks, monotonic time)
        self._vision_ready = False
        self._gpu_file = next((path for pattern in GPU_LOAD_FILES for path in glob.glob(pattern)), None)
        self._gpu_looks = []        # the graphics processor's load, each look since the last reading of the board
        self._stop = threading.Event()
        self._memory = parse_memory(_read("/proc/meminfo"))     # (total, available) MB
        self.available = self._memory is not None
        # This process is the counter with its vision model. Created before
        # that model is loaded, so the rise from here on is what it takes.
        self.track("vision", os.getpid, loading=lambda: not self._vision_ready)
        if self.available:
            own = self._own["vision"] = self._measured["vision"] = parse_own_memory(_read("/proc/self/status"))
            self._pids["vision"] = os.getpid()
            self._before["vision"] = (self._memory[0] - self._memory[1] - own, 0)

    def track(self, key, pid, loading=None):
        """Follow one model's process. `pid` returns its process id, or None
        while it is not running; `loading` returns True while it loads."""
        with self._lock:
            self._tracked[key] = {"pid": pid, "loading": loading or (lambda: False)}

    def vision_ready(self):
        """The counter is analysing frames: its memory has stopped growing."""
        self._vision_ready = True

    def start(self):
        if self.available:
            threading.Thread(target=self._run, daemon=True).start()
            if self._gpu_file:
                threading.Thread(target=self._watch_gpu, daemon=True).start()

    def _watch_gpu(self):
        while not self._stop.wait(GPU_EVERY_S):
            try:
                load = int(_read(self._gpu_file)) / 10
            except ValueError:
                continue
            with self._lock:
                self._gpu_looks.append(load)

    def stop(self):
        self._stop.set()

    # --- when a model works ----------------------------------------------
    def begin(self, key, kind=""):
        """A model starts a piece of work. Returns what end() takes."""
        job = [key, kind, time.time(), None]
        with self._lock:
            self._jobs.append(job)
        return job

    def end(self, job):
        with self._lock:
            job[3] = time.time()

    # --- reading the board -----------------------------------------------
    def _run(self):
        while not self._stop.wait(PERIOD_S):
            try:
                self._read_board()
            except Exception as e:          # a reading must never stop the panel
                print(f"[workload] reading failed: {e}")

    def _read_board(self):
        now, clock = time.time(), time.monotonic()
        memory = parse_memory(_read("/proc/meminfo"))
        cpu = parse_cpu(_read("/proc/stat"))
        board = self._telemetry.snapshot() if self._telemetry else {}
        with self._lock:
            tracked = dict(self._tracked)
        # processes are asked outside the lock: the answers come from other modules
        pids, loading, own, used = {}, {}, {}, {}
        for key, t in tracked.items():
            pid = pids[key] = t["pid"]()
            if pid is None:
                continue
            loading[key] = bool(t["loading"]())
            own[key] = parse_own_memory(_read(f"/proc/{pid}/status"))
            used[key] = parse_process_cpu(_read(f"/proc/{pid}/stat"))

        with self._lock:
            looks, self._gpu_looks = self._gpu_looks, []
            gpu_pct = round(sum(looks) / len(looks)) if looks else board.get("gpu_pct")
            cpu_pct = None
            if cpu and self._last_cpu and cpu[1] > self._last_cpu[1]:
                cpu_pct = round(100 * (cpu[0] - self._last_cpu[0]) / (cpu[1] - self._last_cpu[1]))
            self._last_cpu = cpu
            for key in tracked:
                last = self._last_process_cpu.get(key)
                if used.get(key) is None:
                    self._last_process_cpu.pop(key, None)
                    self._cores.pop(key, None)
                    continue
                if last and last[0] == pids[key] and clock > last[2]:
                    self._cores[key] = round(max(0, used[key] - last[1]) / _TICKS / (clock - last[2]), 2)
                self._last_process_cpu[key] = (pids[key], used[key], clock)

            # the board as it was at the previous reading, for a model that appears now
            in_use_was = self._memory[0] - self._memory[1] if self._memory else None
            size_was = {key: self._size(key) for key in tracked}
            if memory:
                self._memory = memory
            for key in ON_GPU:
                if key in tracked and self._pids.get(key) != pids.get(key):   # gone, new, or restarted
                    for table in (self._before, self._measured, self._settle_at, self._settled):
                        table.pop(key, None)
                    if pids.get(key) is None or in_use_was is None:
                        continue
                    # restarted: what its previous process held is not part of "before"
                    self._before[key] = (in_use_was - size_was[key],
                                         sum(size_was.values()) - size_was[key])
                    # two rises cannot be told apart: another model's measuring ends here
                    for other in ON_GPU:
                        if other != key and other in self._before and other not in self._settled:
                            self._settled[other] = (size_was.get(other, 0), self._own.get(other, 0))
            self._pids = pids
            self._own = own
            if memory:
                in_use = memory[0] - memory[1]
                for key in ON_GPU:
                    if key not in self._before or pids.get(key) is None or key in self._settled:
                        continue
                    was_in_use, was_others = self._before[key]
                    others = sum(self._size(k) for k in tracked if k != key)
                    self._measured[key] = max(0.0, (in_use - was_in_use) - (others - was_others))
                    if not loading.get(key):
                        if now >= self._settle_at.setdefault(key, now + SETTLE_S):
                            self._settled[key] = (self._measured[key], own.get(key, 0))

            self._samples.append((now, board.get("power_w"), gpu_pct, cpu_pct))
            while self._samples and self._samples[0][0] < now - KEEP_S:
                self._samples.popleft()
            for job in self._jobs:
                if job[3] is None and now - job[2] > STUCK_S:
                    job[3] = job[2] + STUCK_S
            while self._jobs and self._jobs[0][3] is not None and self._jobs[0][3] < now - KEEP_S:
                self._jobs.popleft()

    # --- for the dashboard -----------------------------------------------
    def _size(self, key):
        """MB of memory one model holds. Caller holds the lock."""
        if self._pids.get(key) is None:
            return 0.0
        own = self._own.get(key, 0)
        if key not in ON_GPU:
            return own
        if key in self._settled:        # measured: from then on it follows the process's own memory
            held, own_then = self._settled[key]
            return max(0.0, held + own - own_then)
        return self._measured.get(key, own)

    def _parts(self):
        """Who holds the board's memory, in MB. Caller holds the lock."""
        if not self._memory:
            return None
        total, free = self._memory
        parts = {"vision": self._size("vision"), "language": self._size("language"),
                 "speech": self._size("hearing") + self._size("voice")}
        parts["system"] = max(0.0, total - free - sum(parts.values()))
        return {"total_mb": round(total), "free_mb": round(free),
                "parts": {key: round(parts[key]) for key in ("system", "vision", "language", "speech")}}

    def snapshot(self):
        """Everything the panel draws. Times are seconds before now (negative)."""
        now = time.time()
        with self._lock:
            models = {}
            for key, t in self._tracked.items():
                on = self._pids.get(key) is not None
                models[key] = {
                    "on": on,
                    "loading": on and key in ON_GPU and key not in self._settled,
                    "mb": round(self._size(key)),
                    "cores": self._cores.get(key, 0) if on else 0,
                }
            return {
                "window_s": WINDOW_S,
                "cores": os.cpu_count(),
                "memory": self._parts(),
                "models": models,
                "jobs": [[key, kind, round(start - now, 2),
                          None if end is None else round(end - now, 2)]
                         for key, kind, start, end in self._jobs
                         if end is None or end >= now - WINDOW_S],
                "samples": [[round(ts - now, 2), power, gpu, cpu]
                            for ts, power, gpu, cpu in self._samples if ts >= now - WINDOW_S],
            }

    def gpu_pct(self, seconds=5):
        """The graphics processor's load over the last few seconds, in
        percent, or None. Steadier than tegrastats's (see the top)."""
        since = time.time() - seconds
        with self._lock:
            loads = [gpu for ts, _, gpu, _ in self._samples if ts >= since and gpu is not None]
        return round(sum(loads) / len(loads)) if loads and self._gpu_file else None

    def peak_power(self, since, wait=False):
        """The highest power reading since `since` (unix time), in watts, or
        None. For the line under an answer. The reading that was current at
        `since` counts too, and with `wait` the next one is waited for: the
        board is read only twice a second, and a request shorter than that
        would otherwise get the figure from before its work began."""
        if wait and self.available:
            time.sleep(PERIOD_S)
        with self._lock:
            watts = [power for ts, power, _, _ in self._samples
                     if ts >= since - PERIOD_S and power is not None]
        return max(watts) if watts else None
