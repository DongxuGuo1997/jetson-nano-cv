#!/usr/bin/env python3
"""Is the board ready for a demo? Checks a running counter through its dashboard.

    python3 scripts/check_board.py                         on the board itself
    python3 scripts/check_board.py http://<board>:8080     from another computer

It takes about two minutes and needs nothing installed. It checks that the
camera is connected and the counter is at speed, switches the language model
on and waits for it, sends a typed request of every kind and looks at what
each one did, and opens the microphone for one second. On the board itself
it also looks for errors in the service's log.

It leaves things as it found them: settings and an alert rule it changed are
put back, and the counts are never touched. Two exceptions: the language
model stays switched on (it switches itself off after ten idle minutes), and
the requests listed on the dashboard are now the check's own.

Exit status: 0 if everything passed, 1 if a check failed, 2 if the counter
did not answer at all.
"""

import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

MIN_FPS = 25
results = []        # (name, passed)


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)
    return bool(ok)


def skip(name, why):
    print(f"SKIP  {name}  ({why})", flush=True)


def get(path, timeout=10):
    with urllib.request.urlopen(URL + path, timeout=timeout) as reply:
        return reply.read()


def state():
    return json.loads(get("/api/state"))


def post(path, body=None, timeout=120):
    """Returns (HTTP status, the reply's text)."""
    request = urllib.request.Request(URL + path, json.dumps(body or {}).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def lines(text):
    """The objects of a reply that has one JSON object per line."""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def wait_for(ready, seconds):
    """Poll the state until `ready(state)` says so. Returns (state, seconds waited)."""
    started = time.monotonic()
    while True:
        s = state()
        if ready(s) or time.monotonic() - started > seconds:
            return s, time.monotonic() - started
        time.sleep(1)


def speed(name):
    # a counter that has only just started needs up to a minute to get going
    _, waited = wait_for(lambda s: (s["stats"].get("fps") or 0) >= MIN_FPS, 90)
    if waited > 5:
        print(f"      (waited {waited:.0f} s for the counter to get up to speed)", flush=True)
    readings = []
    for _ in range(5):
        readings.append(state()["stats"])
        time.sleep(1)
    slowest = min(r.get("fps") or 0 for r in readings)
    check(name, slowest >= MIN_FPS,
          f"{slowest:.0f} frames a second at the slowest, {readings[-1].get('infer_ms', '?')} ms per frame")


def ask(text):
    """One typed request. Returns (the final line, all lines, seconds it took)."""
    started = time.monotonic()
    got = lines(post("/api/assistant", {"text": text})[1])
    final = next((line for line in reversed(got) if "done" in line or "error" in line), {})
    return final, got, time.monotonic() - started


def requests(s):
    """Typed requests of every kind, each with a test of the final line `f`
    and of the dashboard's state `s` afterwards."""
    pose = s["info"].get("pose")
    readings = s["telemetry"].get("power_w") is not None
    answer = lambda f: f.get("answer") or ""
    setting = lambda name, value: lambda f, s: s["settings"][name] is value
    rule = lambda s: (s["vlm"].get("watch") or {}).get("rule")
    return [
        ("How many people have left today?", lambda f, s: "left today" in answer(f)),
        # before 1 pm the answer is "That time has not come yet today."
        ("How many people came in after 1 pm?", lambda f, s: "since 13:00" in f.get("understood", "")),
        ("How many people left in the last hour?", lambda f, s: "in the last hour" in answer(f)),
        ("How many people came in yesterday?", lambda f, s: "only count today" in answer(f)),
        ("How many people are inside right now?", lambda f, s: "right now" in answer(f)),
        ("How hot is the board?", lambda f, s: ("degrees" in answer(f) and "watts" in answer(f)) if readings
            else "The board" in answer(f) or "no readings" in answer(f)),
        ("Turn on privacy blur", setting("privacy", True)),
        ("Turn off the blur", setting("privacy", False)),
        ("Show the heatmap", setting("heatmap", True)),
        ("Switch off the heatmap", setting("heatmap", False)),
        ("Start a show of hands", setting("hands", True) if pose else lambda f, s: "pose model" in answer(f)),
        ("Stop the show of hands", setting("hands", False) if pose else lambda f, s: "pose model" in answer(f)),
        ("Switch to headcount mode", lambda f, s: s["settings"]["mode"] == "count"),
        ("Go back to counting people at the entrance", lambda f, s: s["settings"]["mode"] == "entrance"),
        ("Alert me when someone is holding a cup", lambda f, s: rule(s) == "someone is holding a cup"),
        ("Stop watching", lambda f, s: rule(s) is None and answer(f) == "Stopped watching."),
        ("Cancel the alert", lambda f, s: answer(f) == "No alert was set."),
        ("What can you see?", lambda f, s: len(answer(f)) > 15
            and f.get("understood") == "A question about the picture"),
        ("What is the capital of France?", lambda f, s: "only help with this camera" in answer(f)),
        ("", lambda f, s: "error" in f),
    ]


def microphone():
    """Open the microphone for a second. Whatever it picks up, the board
    must take the recording and say what it made of it."""
    code, body = post("/api/voice/start")
    if code != 200:
        try:
            body = json.loads(body).get("error", body)
        except ValueError:
            pass
        return check("microphone opens", False, body.strip()[:160])
    time.sleep(1.0)
    first = (lines(post("/api/voice/stop")[1]) or [{}])[0]
    problem = first.get("error", "")
    fine = "heard" in first or "too quiet" in problem or "did not catch" in problem
    outcome = ("speech was heard" if "heard" in first else "nobody spoke, as expected") if fine else problem
    check("microphone opens and a recording is handled", fine,
          f"sound level {first.get('level', '?')}; {outcome}")


def service_log(since):
    host = urlsplit(URL).hostname
    if host not in ("localhost", "127.0.0.1") or not shutil.which("journalctl"):
        return skip("no errors in the service log", "run this on the board itself to include it")
    active = subprocess.run(["systemctl", "--user", "is-active", "people-counter"],
                            capture_output=True, text=True).stdout.strip()
    if active != "active":
        return skip("no errors in the service log", "the counter is not running as the people-counter service")
    log = subprocess.run(["journalctl", "--user", "-u", "people-counter", "--since", f"@{int(since)}",
                          "--no-pager", "-q"], capture_output=True, text=True).stdout
    bad = [line for line in log.splitlines() if "traceback" in line.lower() or "error" in line.lower()]
    check("no errors in the service log", not bad, bad[0][-120:] if bad else "")


def main():
    started = time.time()
    try:
        s = state()
    except urllib.error.HTTPError as e:
        why = ("the dashboard asks for a password, and this check cannot log in"
               if e.code == 401 else f"it answered with HTTP {e.code}")
        print(f"The counter at {URL} cannot be checked: {why}.")
        return 2
    except (OSError, ValueError):
        print(f"The counter does not answer at {URL}.\n"
              "Start it on the board with:  systemctl --user start people-counter")
        return 2
    print(f"Checking {URL}: {s['info'].get('device', '?')}, {s['info'].get('model', '?')}, "
          f"up {s['uptime_s'] // 60} min\n")

    # --- the counter itself
    check("camera connected", bool(s.get("camera")))
    speed("counting at speed")
    check("dashboard page loads", b"<title>" in get("/"))
    check("a picture from the camera can be fetched", get("/snapshot.jpg")[:2] == b"\xff\xd8")
    if s["telemetry"].get("power_w") is None:
        skip("the board's readings", "no power or temperature figures on this machine")
    else:
        t = s["telemetry"]
        check("the board's readings", t.get("temp_c") is not None, f"{t['power_w']} W, {t.get('temp_c')} °C")
    if s.get("workload"):
        memory = json.loads(get("/api/workload"))["memory"]
        total = sum(memory["parts"].values()) + memory["free_mb"]
        check('"Inside the board" has its figures', abs(total - memory["total_mb"]) <= 50,
              f"{memory['free_mb'] / 1024:.1f} of {memory['total_mb'] / 1024:.1f} GB free")
    else:
        skip('"Inside the board" has its figures', "not available on this machine")

    # --- the language model and the requests
    if s["vlm"] is None:
        skip("language model, requests and voice", "no vlm: block in the config")
    else:
        before, rule_before = s["settings"], (s["vlm"].get("watch") or {}).get("rule")
        if s["vlm"]["status"] != "ready":
            post("/api/vlm", {"on": True})
        s, waited = wait_for(lambda s: s["vlm"]["status"] in ("ready", "error"), 150)
        ready = check("language model loads", s["vlm"]["status"] == "ready",
                      s["vlm"].get("error") or f"{waited:.0f} s")
        if s["voice"] is None:
            skip("speech models load", "no voice: block in the config")
        elif ready:
            s, waited = wait_for(lambda s: s["voice"]["status"] in ("ready", "error"), 90)
            check("speech models load", s["voice"]["status"] == "ready", s["voice"].get("error") or f"{waited:.0f} s")
        if not ready:
            skip("requests and microphone", "they need the language model")
        else:
            peaks = []
            for text, test in requests(s):
                final, got, seconds = ask(text)
                try:
                    ok = bool(test(final, state()))
                except (KeyError, TypeError):
                    ok = False
                said = final.get("answer") or final.get("error") or "no reply"
                check(f"request: {text or '(nothing typed)'}", ok, f"{seconds:.1f} s: {said[:70]}")
                peaks.append(got[-1].get("peak_w") if got else None)
            if s.get("workload"):
                check("every reply ends with the peak power", all(isinstance(p, (int, float)) for p in peaks),
                      f"highest {max((p for p in peaks if p is not None), default='?')} W")
            if s["voice"] is not None and s["voice"]["status"] == "ready":
                microphone()
            # asked last, so that it is what the dashboard is left showing
            final, _, seconds = ask("How many people came in today?")
            entered = state()["stats"].get("in", 0)
            forms = {"Nobody came in today." if n == 0 else "1 person came in today." if n == 1
                     else f"{n} people came in today." for n in (entered, entered - 1)}
            check("request: How many people came in today?", final.get("answer") in forms,
                  f"{seconds:.1f} s: {final.get('answer') or final.get('error')}; the dashboard says {entered}")

        # --- put back what the requests changed
        now = state()
        changed = {key: value for key, value in before.items() if now["settings"].get(key) != value}
        if changed:
            post("/api/settings", changed)
        if rule_before != (now["vlm"].get("watch") or {}).get("rule"):
            post("/api/watch", {"rule": rule_before or ""})
        now = state()
        check("settings are as they were before the check",
              now["settings"] == before and (now["vlm"].get("watch") or {}).get("rule") == rule_before,
              f"had to put back: {', '.join(changed)}" if changed else "")

    speed("still counting at speed")
    service_log(started)

    failed = [name for name, ok in results if not ok]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
    for name in failed:
        print(f"  failed: {name}")
    if s["vlm"] is not None:
        print("The language model is left switched on; it switches itself off after ten idle minutes.")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080").rstrip("/")
    sys.exit(main())
