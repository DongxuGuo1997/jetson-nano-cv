"""Device telemetry for the dashboard: power, GPU/CPU load, temperature, RAM.

On a Jetson this reads `tegrastats` (no sudo needed). On any other machine
the tool is missing and the dashboard simply hides the device panel.
"""

import platform
import re
import shutil
import subprocess
import threading
from collections import deque

_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_CPU = re.compile(r"CPU \[([^\]]*)\]")
_GPU = re.compile(r"GR3D_FREQ (\d+)%")
_TEMP = re.compile(r"tj@([\d.]+)C")
_POWER = re.compile(r"VDD_IN (\d+)mW")


def device_name():
    """Short board name for the dashboard header, e.g. "Jetson Orin Nano Super"
    (the device tree says "NVIDIA Jetson Orin Nano Engineering Reference
    Developer Kit Super")."""
    try:
        with open("/proc/device-tree/model") as f:
            name = f.read().strip("\x00\n ")
    except OSError:
        return f"{platform.node()} ({platform.machine()})"
    for filler in ("NVIDIA ", "Engineering Reference ", "Developer Kit "):
        name = name.replace(filler, "")
    return " ".join(name.split())


def parse_line(line):
    """Turn one tegrastats line into a dict; fields it lacks are omitted."""
    out = {}
    if m := _RAM.search(line):
        out["ram_used_mb"], out["ram_total_mb"] = int(m[1]), int(m[2])
    if m := _CPU.search(line):
        loads = [int(c.split("%")[0]) for c in m[1].split(",") if "%" in c]
        if loads:
            out["cpu_pct"] = round(sum(loads) / len(loads))
    if m := _GPU.search(line):
        out["gpu_pct"] = int(m[1])
    if m := _TEMP.search(line):
        out["temp_c"] = round(float(m[1]), 1)
    if m := _POWER.search(line):
        out["power_w"] = round(int(m[1]) / 1000, 1)
    return out


class Telemetry:
    def __init__(self, interval_ms=500):
        self.interval_ms = interval_ms
        self.available = shutil.which("tegrastats") is not None
        self._lock = threading.Lock()
        self._latest = {}
        # GR3D_FREQ is an instant sample: the tiles get its average over 5 s
        self._gpu = deque(maxlen=max(1, round(5000 / interval_ms)))
        self._proc = None

    def start(self):
        if not self.available:
            return
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self._proc.stdout:
            sample = parse_line(line)
            if "gpu_pct" in sample:
                self._gpu.append(sample["gpu_pct"])
                sample["gpu_pct"] = round(sum(self._gpu) / len(self._gpu))
            with self._lock:
                self._latest = sample

    def snapshot(self):
        with self._lock:
            return dict(self._latest)

    def stop(self):
        if self._proc is not None:
            self._proc.terminate()
