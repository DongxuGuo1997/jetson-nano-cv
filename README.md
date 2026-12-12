# Office Person Counter — Jetson Orin Nano

Real-time person detection and counting for the office, built for a Jetson
Orin Nano with a Logitech USB camera. YOLOv8n detects people, ByteTrack
follows them across frames, and a virtual line across the doorway turns
crossings into an occupancy count.

Two modes (set `mode:` in `config.yaml`):

- **`count`** — how many people are visible in the frame right now
- **`entrance`** — point the camera at the door; people crossing the line
  are counted in/out, and occupancy = entered − exited

No faces, no identities — it only counts bodies, which keeps it GDPR-clean.

## 1. Quickstart on a PC (no camera needed)

USB cameras aren't directly usable from WSL2, so test with a video file
first (see below for using the real camera via a network stream):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# any clip with people walking works; put it in videos/
python -m src.app --source videos/office.mp4
```

A window opens with boxes, track IDs, the counting line, and live stats;
the same view is served at <http://localhost:8080>. The YOLOv8n weights
(~6 MB) download automatically on first run. Press `q` to quit.

### Using the real camera under WSL2

Forwarding the camera with usbipd-win does not work for video: the device
enumerates and `/dev/video0` appears, but webcam streaming uses
isochronous USB transfers that the USB/IP bridge drops (`vhci_hcd:
urb->status -104` in dmesg). Instead, capture on Windows with ffmpeg
(`winget install Gyan.FFmpeg`) and push the stream into WSL:

```bash
# one command: starts the counter, waits for it, then streams the camera
./scripts/run_demo.sh "Logitech StreamCam"
```

Ctrl-C stops everything; watch at <http://localhost:8080>. To run the two
halves by hand instead (start the counter first, wait for the
"[web] dashboard" line, then start the stream):

```bash
# terminal 1 — the counter, listening for the stream
python -m src.app --source "tcp://0.0.0.0:8091?listen=1"

# terminal 2 — pushes the camera from Windows into WSL
./scripts/stream_from_windows.sh "Logitech StreamCam" 8091
```

On the Jetson none of this applies — the camera is just `source: 0`.

## The dashboard

With `web: true` the counter serves a dashboard at `http://<device-ip>:8080`:

- live video with tracked people, their trails and the counting line
- occupancy, in/out totals for today, a 10-minute chart and a door-activity log
- device panel (on a Jetson): frame rate, AI latency, power draw, GPU/CPU load,
  temperature and memory, read from `tegrastats`
- live controls: entrance/headcount mode, privacy blur (pixelates every
  person), heatmap, trails, move the counting line by clicking two points,
  flip in/out, reset counts

Crossing events are logged to `data/counter.db` (time, track number,
direction — never images), so today's totals survive a restart. The
dashboard has no login by default: anyone who can reach the port can watch
the stream and change these settings. Set `web_password` in `config.yaml`
to require one (any user name, that password). It is sent unencrypted over
plain HTTP, so still keep the dashboard on a trusted network or VPN.

## 2. Deploying on the Jetson Orin Nano

Full walkthrough (flashing, environment, run-on-boot, troubleshooting):
**[JETSON_SETUP.md](JETSON_SETUP.md)**. The short version, assuming
JetPack 6.x is already flashed:

```bash
# PyTorch with CUDA — the plain PyPI wheel is CPU-only on Jetson.
# Grab the wheel matching your JetPack from:
#   https://developer.nvidia.com/embedded/downloads  (search "PyTorch")
# or follow https://docs.ultralytics.com/guides/nvidia-jetson/
pip install torch-*.whl torchvision-*.whl

pip install -r requirements.txt

# verify the camera (Logitech cams should list MJPG 1280x720@30)
./scripts/check_camera.sh

# first run, straight from the .pt weights
python -m src.app --headless
```

Then make it fast:

```bash
# one-time TensorRT export, takes a few minutes on the Orin
./scripts/export_tensorrt.sh yolov8n.pt

# point config.yaml at it:  model: yolov8n.engine
python -m src.app --headless
```

Expect roughly 15–20 FPS from the `.pt` weights and 60+ FPS from the
TensorRT engine at `imgsz: 640`. Run `sudo jetson_clocks` and the MAXN
power mode (`sudo nvpmodel -m 0`) for best throughput.

With `--headless` there is no video window — watch the live stream and
stats from any browser on the office network at `http://<jetson-ip>:8080`.

## 3. Configuration

Everything lives in `config.yaml`:

| Key | Meaning |
| --- | --- |
| `source` | camera index (`0`) or video file path |
| `model` | `yolov8n.pt`, or `yolov8n.engine` after export |
| `mode` | `count` or `entrance` |
| `line` | counting line, `[[x1, y1], [x2, y2]]` in 0..1 coords |
| `swap_direction` | flip if in/out are reversed for your camera angle |
| `conf` / `imgsz` | detection confidence threshold / inference size |
| `headless` | disable the local video window |
| `web` / `web_port` | browser dashboard (MJPEG stream + JSON `/stats`) |

**Placing the line:** open the dashboard, look at where people pass through
the doorway, and set the line to cut across that path (people must cross
it, not walk parallel to it). The line is drawn in yellow so you can
adjust and re-run. Crossings are detected at the bottom-center of each
person's box — roughly their feet.

`--source`, `--mode`, and `--headless` can also be passed on the command
line to override the config for a single run.

## Project layout

```
src/app.py       main loop: capture → track → count → annotate → display/serve
src/capture.py   camera/video-file handling (forces MJPG on Logitech cams)
src/counter.py   line-crossing counter (side-of-line sign flips per track)
src/web.py       Flask dashboard: MJPEG stream + /stats JSON
scripts/         camera probe + TensorRT export helpers
```

## Ideas for next steps

- Log occupancy over time to SQLite and chart it on the dashboard
- DeepStream pipeline for multi-camera or higher FPS
- Stream detections (JSON over MQTT/UDP) into a UE5 scene for a 3D
  office digital twin
