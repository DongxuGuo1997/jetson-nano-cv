#!/usr/bin/env bash
# One-command live demo under WSL2: starts the person counter, waits until
# it is actually listening, then pushes the Windows webcam into it.
# Ctrl-C stops everything. Dashboard: http://localhost:8080
#
# Usage: ./scripts/run_demo.sh ["Logitech StreamCam"] [stream port]
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CAM="${1:-Logitech StreamCam}"
PORT="${2:-}"

PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY=python

# pick a stream port with no lingering socket (a fresh listener cannot bind
# while an old connection on the port sits in TIME_WAIT)
if [ -z "$PORT" ]; then
    for p in 8091 8092 8093 8094 8095; do
        ss -tan | grep -q ":$p " || { PORT=$p; break; }
    done
    [ -n "$PORT" ] || { echo "[demo] no free port in 8091-8095" >&2; exit 1; }
fi

# no display (plain WSL terminal) -> skip the OpenCV window, use the browser
HEADLESS=""
[ -n "$DISPLAY" ] || HEADLESS="--headless"

echo "[demo] starting counter (stream port $PORT)..."
(cd "$ROOT" && exec "$PY" -m src.app --source "tcp://0.0.0.0:$PORT?listen=1" $HEADLESS) &
APP_PID=$!
trap 'kill $APP_PID 2>/dev/null; wait $APP_PID 2>/dev/null' EXIT

for _ in $(seq 1 60); do
    kill -0 "$APP_PID" 2>/dev/null || { echo "[demo] counter exited during startup" >&2; exit 1; }
    ss -tln | grep -q ":$PORT " && break
    sleep 1
done
ss -tln | grep -q ":$PORT " || { echo "[demo] counter never started listening" >&2; exit 1; }

echo "[demo] dashboard:  http://localhost:8080"
echo "[demo] streaming camera — Ctrl-C stops everything"
"$ROOT/scripts/stream_from_windows.sh" "$CAM" "$PORT"
