"""Inside the board (src/workload.py), against a simulated board: a
stand-in /proc whose memory, processes and processor time the checks set by
hand, and a clock they move by hand."""

import os
import unittest
from unittest import mock

from src import workload as W


class Clock:
    """Stands in for the time module inside workload.py."""

    def __init__(self):
        self.t = 1_000_000.0

    def time(self):
        return self.t

    def monotonic(self):
        return self.t


class Board:
    """The simulated machine: memory in MB, and processes with their own
    memory (MB) and processor time (ticks, 100 a second per core)."""

    def __init__(self):
        self.total, self.avail = 7421, 5900
        self.cpu = [1000, 0, 500, 8000, 100, 0, 0, 0]      # user nice system idle iowait ...
        self.procs = {os.getpid(): {"own": 50, "ticks": 0}}

    def read(self, path):
        if path == "/proc/meminfo":
            return (f"MemTotal:       {self.total * 1024} kB\nMemFree:  100 kB\n"
                    f"MemAvailable:   {int(self.avail * 1024)} kB\n")
        if path == "/proc/stat":
            return "cpu  " + " ".join(map(str, self.cpu)) + "\ncpu0 1 2 3 4\n"
        parts = path.split("/")
        pid = os.getpid() if parts[2] == "self" else int(parts[2])
        process = self.procs.get(pid)
        if process is None:
            return ""
        if parts[3] == "status":
            return (f"Name:\tx\nVmRSS:\t  999999 kB\nRssAnon:\t  {int(process['own'] * 1024)} kB\n"
                    "RssFile:\t  512000 kB\nRssShmem:\t       0 kB\n")
        if parts[3] == "stat":
            return (f"{pid} (llama server) S 1 2 3 4 5 6 7 8 9 10 {process['ticks']} 0 0 0 20 0 8 0 "
                    "100 200 300\n")
        return ""


class Tele:
    """Stands in for telemetry.py (tegrastats)."""
    power = 7.0
    gpu = 40

    def snapshot(self):
        return {"power_w": self.power, "gpu_pct": self.gpu}


class Readers(unittest.TestCase):
    """The functions that pick figures out of /proc's text."""

    def test_memory(self):
        self.assertEqual(W.parse_memory(Board().read("/proc/meminfo")), (7421.0, 5900.0))
        self.assertIsNone(W.parse_memory(""))
        self.assertIsNone(W.parse_memory("MemTotal: 5 kB"))

    def test_own_memory_leaves_out_mapped_files(self):
        text = "RssAnon:  1024 kB\nRssFile: 99999 kB\nRssShmem: 2048 kB\n"
        self.assertEqual(W.parse_own_memory(text), 3.0)
        self.assertEqual(W.parse_own_memory(""), 0)             # a process that is gone

    def test_processor_time(self):
        self.assertEqual(W.parse_cpu("cpu  10 0 5 80 5 0 0 0 0 0\ncpu0 1 1 1 1"), (15, 100))
        self.assertIsNone(W.parse_cpu(""))
        self.assertIsNone(W.parse_cpu("intr 5"))

    def test_a_process_name_with_spaces_and_brackets(self):
        self.assertEqual(W.parse_process_cpu("12 (a (b) c) S 1 2 3 4 5 6 7 8 9 10 700 30 0 0 20"), 730)
        self.assertIsNone(W.parse_process_cpu(""))


class SimulatedBoard(unittest.TestCase):
    def setUp(self):
        self.clock, self.board = Clock(), Board()
        # no GPU load file, also when these checks run on a real Jetson
        for name, value in (("time", self.clock), ("_read", self.board.read), ("GPU_LOAD_FILES", ())):
            patch = mock.patch.object(W, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def check(self, name, ok, detail=""):
        with self.subTest(name):
            self.assertTrue(ok, detail)

    def test_a_session(self):
        """Start the counter, load the models, use them, switch them off and
        on again: the memory figures, the processor load, the jobs."""
        clock, board, check, tele, me = self.clock, self.board, self.check, Tele(), os.getpid()
        w = W.Workload(tele)
        check("available where /proc/meminfo can be read", w.available)
        lang = {"pid": None, "loading": False}; hear = {"pid": None}; voice = {"pid": None}
        w.track("language", lambda: lang["pid"], lambda: lang["loading"])
        w.track("hearing", lambda: hear["pid"]); w.track("voice", lambda: voice["pid"])
        def tick(seconds=0.5, busy=0, n=1):
            for _ in range(n):
                clock.t += seconds
                board.cpu[0] += busy; board.cpu[3] += int(seconds * 600) - busy     # 6 cores x 100 ticks a second
                w._read_board()
        def parts(): return w.snapshot()["memory"]["parts"]

        # The simulated processes report own memory the way a Jetson does for a model on
        # the graphics processor: wrongly (here: far too much). Only the board's memory
        # in use is right, and that is what the figures must follow.
        board.avail = 5900 - 1052; board.procs[me]["own"] = 1400
        tick()
        s = w.snapshot()
        check("vision while loading: 50 at start + 1052 the board lost", s["models"]["vision"]["mb"] == 1102 and s["models"]["vision"]["loading"], s["models"]["vision"])
        check("system = in use before, less the process's 50", parts() == {"system": 1471, "vision": 1102, "language": 0, "speech": 0}, parts())
        check("free memory reported", s["memory"]["free_mb"] == 4848 and s["memory"]["total_mb"] == 7421)
        w.vision_ready(); tick(n=2)
        check("vision still being measured for 3 s after ready", w.snapshot()["models"]["vision"]["loading"])
        tick(n=6)
        check("vision settled", not w.snapshot()["models"]["vision"]["loading"])
        # afterwards its own memory grows by 100: the figure follows
        board.procs[me]["own"] = 1500; board.avail -= 100; tick()
        check("vision after settling follows its own memory", parts()["vision"] == 1202 and parts()["system"] == 1471, parts())
        # something else on the board takes 200 MB: it goes to system, not to a model
        board.avail -= 200; tick()
        check("other programs' memory lands in system", parts() == {"system": 1671, "vision": 1202, "language": 0, "speech": 0}, parts())

        # --- the language model and the speech helpers load together
        lang.update(pid=500, loading=True); hear["pid"] = 501; voice["pid"] = 502
        board.procs.update({500: {"own": 30, "ticks": 0}, 501: {"own": 5, "ticks": 0}, 502: {"own": 5, "ticks": 0}})
        board.avail -= 20; tick()
        p = parts()
        check("just started: tiny shares", p["language"] == 10 and p["speech"] == 10 and p["system"] == 1671, p)
        board.procs[500]["own"] = 1700; board.procs[501]["own"] = 185; board.procs[502]["own"] = 60
        board.avail -= 235 + 1090          # the speech helpers' own memory + what the language model really took
        tick()
        p = parts()
        check("half loaded: language 1100 (its own figure says 1700)", p["language"] == 1100 and p["speech"] == 245 and p["system"] == 1671 and p["vision"] == 1202, p)
        check("language reported as loading", w.snapshot()["models"]["language"]["loading"])
        board.procs[500]["own"] = 2900; board.procs[502]["own"] = 123
        board.avail -= 63 + 1186
        tick()
        p = parts()
        check("loaded: language 2286, speech 308 exactly", p["language"] == 2286 and p["speech"] == 308, p)
        lang["loading"] = False; tick(n=8)
        check("language settled 3 s after ready", not w.snapshot()["models"]["language"]["loading"])
        # first picture question: the process grows by 200; the board loses 280
        board.procs[500]["own"] = 3100; board.avail -= 280; tick()
        p = parts()
        check("after settling: language follows its own growth (2486), the rest goes to system (1751)", p["language"] == 2486 and p["system"] == 1751, p)
        total = sum(p.values()) + w.snapshot()["memory"]["free_mb"]
        check("the parts and free add up to the total", abs(total - 7421) <= 2, total)

        # --- processor
        board.procs[501]["ticks"] += 200     # 4 cores for half a second
        tick(busy=210)
        s = w.snapshot()
        check("speech-to-text: 4 cores busy", s["models"]["hearing"]["cores"] == 4.0, s["models"]["hearing"])
        check("whole board: 70% busy (210 of 300 ticks)", s["samples"][-1][3] == 70, s["samples"][-1])
        check("no GPU load file: the sample takes tegrastats's figure", s["samples"][-1][1] == 7.0 and s["samples"][-1][2] == 40 and w.gpu_pct() is None)
        w._gpu_file = "/sys/gpu/load"; w._gpu_looks = [50.0, 700 / 10, 0.0, 40.0]; tick()
        check("GPU load file: the looks since the last reading are averaged", w.snapshot()["samples"][-1][2] == 40 and w._gpu_looks == [] and w.gpu_pct(0.2) == 40, w.snapshot()["samples"][-1])
        w._gpu_file = None
        tick()
        check("idle again: 0 cores", w.snapshot()["models"]["hearing"]["cores"] == 0)

        # --- jobs
        with W.working(w, "language", "picture"):
            clock.t += 3.5
        with W.working(None, "language"):        # no workload object: nothing happens
            pass
        job = w.begin("hearing")
        clock.t += 1.0
        s = w.snapshot()
        check("finished job: kind, start and end relative to now", s["jobs"][0] == ["language", "picture", -4.5, -1.0], s["jobs"])
        check("job in progress: end is None", s["jobs"][1] == ["hearing", "", -1.0, None], s["jobs"])
        w.end(job)
        tele.power = 15.2; tick(); tele.power = 9.0; tick()
        check("peak power since a moment", w.peak_power(clock.t - 1.2) == 15.2 and w.peak_power(clock.t + 5) is None)
        check("peak power: the reading current at the start counts", w.peak_power(clock.t + 0.3) == 9.0 and w.peak_power(clock.t - 0.2) == 15.2)
        try:
            with W.working(w, "voice"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        check("a job that fails is still closed", all(j[3] is not None for j in w.snapshot()["jobs"]))
        stuck = w.begin("language", "text")
        tick(seconds=10, n=19)
        check("a job open for 3 minutes is closed", stuck[3] is not None and stuck[3] - stuck[2] == W.STUCK_S)
        tick(seconds=10, n=8)
        s = w.snapshot()
        check("old jobs and samples are dropped", s["jobs"] == [] and all(t >= -60 for t, *_ in s["samples"]) and len(w._jobs) == 0, (s["jobs"], len(w._jobs)))

        # --- the language model is switched off, then on again (new process)
        lang["pid"] = hear["pid"] = voice["pid"] = None
        for pid in (500, 501, 502): del board.procs[pid]
        board.avail += 2486 + 308; tick()
        p = parts()
        check("switched off: language and speech 0", p == {"system": 1751, "vision": 1202, "language": 0, "speech": 0}, p)
        check("models reported off", not w.snapshot()["models"]["language"]["on"] and w.snapshot()["models"]["language"]["mb"] == 0)
        lang.update(pid=600, loading=True); board.procs[600] = {"own": 2500, "ticks": 0}; board.avail -= 1800; tick()
        check("on again: measured afresh", parts()["language"] == 1800 and parts()["system"] == 1751, parts())
        lang["pid"] = 601; board.procs[601] = {"own": 150, "ticks": 0}; del board.procs[600]; board.avail += 1800 - 100; tick()
        check("restarted under a new process id: starts from nothing", parts()["language"] == 100 and parts()["system"] == 1751, parts())
        board.avail -= 700; board.procs[601]["own"] = 1100; tick()
        check("restarted: measured afresh", parts()["language"] == 800 and parts()["system"] == 1751, parts())

    def test_two_models_are_never_measured_at_once(self):
        """The language model appears while vision is still being measured
        (no camera at start, so vision never got "ready")."""
        clock, check, me = self.clock, self.check, os.getpid()
        board2 = self.board
        w2 = W.Workload(None); l2 = {"pid": None}
        w2.track("language", lambda: l2["pid"], lambda: True)
        def tick2():
            clock.t += 0.5; w2._read_board()
        board2.avail -= 400; board2.procs[me]["own"] = 700; tick2()
        l2["pid"] = 700; board2.procs[700] = {"own": 0, "ticks": 0}; tick2()
        board2.procs[700]["own"] = 1500; board2.avail -= 1300; tick2()
        p = w2.snapshot()["memory"]["parts"]
        check("two models are never measured at once", p["vision"] == 450 and p["language"] == 1300 and p["system"] == 1471, p)
        check("the first one counts as settled then", not w2.snapshot()["models"]["vision"]["loading"] and w2.snapshot()["models"]["language"]["loading"])
        check("no telemetry: samples still have the processor load", w2.snapshot()["samples"][-1][1] is None)

    def test_a_machine_without_proc(self):
        check = self.check
        W._read = lambda path: ""
        w3 = W.Workload(None)
        check("not available without /proc", w3.available is False)
        w3.start(); w3.stop()
        check("snapshot still answers", w3.snapshot()["memory"] is None)


if __name__ == "__main__":
    unittest.main()
