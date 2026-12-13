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
- occupancy, in/out totals for today, a 10-minute chart and an activity log
- device panel (on a Jetson): frame rate, AI latency, power draw, GPU/CPU load,
  temperature and memory, read from `tegrastats`
- live controls: entrance/headcount mode, privacy blur (pixelates every
  person), heatmap, trails, move the counting line by clicking two points,
  flip in/out, reset counts
- **Show of hands** (pose models only): counts the people in view with a
  hand raised, "3 of 7 in view", for a quick vote in a meeting. A hand
  counts when the wrist is above the nose (or, seen from behind, well
  above the shoulders) for a few frames in a row.
- **Restricted zone**: click **Draw zone** and then four corners on the
  video. While someone stands in the zone it turns solid red, the video
  shows an alert with how long they have been there, and entering and
  leaving are written to the activity log. A person is inside when the
  bottom-centre of their box (their feet) is inside the outline, so draw
  the zone on the floor. Zone events are kept in memory only.

If the camera is unplugged (or missing at start), the counter keeps
running, the dashboard shows "Camera disconnected", and it picks the camera
up again when it is plugged back in.

Crossing events are logged to `data/counter.db` (time, track number,
direction — never images), so today's totals survive a restart. The
dashboard has no login by default: anyone who can reach the port can watch
the stream and change these settings. Set `web_password` in `config.yaml`
to require one (any user name, that password). It is sent unencrypted over
plain HTTP, so still keep the dashboard on a trusted network or VPN.

## Ask the camera (optional vision-language model)

With a `vlm:` block in `config.yaml`, the dashboard gets an "Ask the camera"
card: type a question ("What is the person doing?") and a small
vision-language model answers about the current frame in a few seconds,
entirely on the device. The counter keeps running at full speed meanwhile.

It uses [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`
and a GGUF model. Setup on the Jetson (no sudo; the CUDA build takes about
40 minutes on an Orin Nano):

```bash
mkdir -p ~/llm/models && cd ~/llm
python3 -m venv venv && venv/bin/pip install cmake
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
export PATH=$HOME/llm/venv/bin:/usr/local/cuda/bin:$PATH
cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build -j4 --target llama-server

cd ~/llm/models   # Qwen3-VL 2B, Apache-2.0, about 1.6 GB in total
base=https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main
curl -LO $base/Qwen3VL-2B-Instruct-Q4_K_M.gguf
curl -LO $base/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf
```

Then uncomment the `vlm:` block in `config.yaml` and restart the counter.

Things to know:

- The model is loaded only when switched on in the dashboard (about 30 s)
  and unloaded after `idle_minutes` without a question. It takes roughly
  2.5-3 GB of the Orin Nano's 8 GB shared memory, leaving about 1 GB free
  next to the pose model, and power rises from about 7 W to about 16 W
  while it is answering.
- The server is started with unified-memory allocation and without
  auto-fit or prompt cache (`src/vlm.py`); without these llama.cpp is
  known to fail with NvMap allocation errors on JetPack 7.
- A 2B model describes scenes reasonably but makes mistakes. Treat its
  answers as a demo of on-device language+vision, not as measurements;
  the counts come from the detector.
- Answers are streamed: the first words appear once the model has looked
  at the image (2-4 s on the Orin Nano) and the rest follow as generated.
  `POST /api/ask/stream` returns one JSON object per line; `POST /api/ask`
  returns the whole answer at once.
- **Narration:** while the model is on, each person who crosses the line
  or steps into the restricted zone is described in one sentence a few
  seconds later (`narrate: true`, or
  the "Narrate door events" switch). Captions appear in the activity log
  and are kept in memory only, never written to the database.
- **Alert rules in plain English:** type a statement next to "Alert me
  when…", for example "someone is holding a cup", and press Watch. The
  model is asked whether it is true about every two to three seconds,
  on a reduced-size frame (about 0.6 s per check on the Orin Nano). When the
  answer turns to yes, an alert appears on the video and in the activity
  log. One rule at a time. While a rule is set the model stays loaded, and
  the video frame rate dips during each check. A small model answers such
  questions wrongly now and then, more often for small or dark objects, so
  use it to show the idea, not as a safety system.
  `POST /api/watch {"rule": "..."}` sets a rule; an empty rule clears it.
- **Presentation view:** the button in the header (or `/#present`) gives a
  full-screen layout with large video and numbers and no controls. Keys:
  D describe the scene, V show of hands, Z restricted zone, P privacy blur,
  H heatmap, S skeleton, Esc exit.
- The model sees the clean camera frame (even when privacy blur is on in
  the dashboard), on the device only; frames are not stored.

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

### Starting and stopping it by command

`scripts/people-counter.service` runs the counter in the background as a
systemd *user* service: it keeps running after you log out and restarts if
it crashes. No sudo needed. The file expects the repo at
`~/projects/jetson-nano-cv` with its virtualenv in `.venv`; edit the two
paths in it if yours differ.

Install it once, on the Jetson:

```bash
mkdir -p ~/.config/systemd/user
cp scripts/people-counter.service ~/.config/systemd/user/
loginctl enable-linger "$USER"    # lets it keep running when nobody is logged in
systemctl --user daemon-reload
```

Then:

```bash
systemctl --user start people-counter       # start
systemctl --user stop people-counter        # stop
systemctl --user restart people-counter     # restart, e.g. after editing config.yaml
systemctl --user is-active people-counter   # running? prints active or inactive
journalctl --user -u people-counter -f      # follow the log
```

The same commands work from another computer over SSH:

```bash
ssh <user>@<jetson-ip> 'systemctl --user start people-counter'
ssh <user>@<jetson-ip> 'systemctl --user stop people-counter'
```

The dashboard answers a few seconds after `start`. Allow about half a
minute for the video to appear, and about a minute if the board has just
booted, while the model loads.

Installed this way the counter does not start at boot; you start it when
you want it. To change that:

```bash
systemctl --user enable people-counter      # start at every boot
systemctl --user disable people-counter     # back to starting it by hand
```

## 3. Configuration

Everything lives in `config.yaml`:

| Key | Meaning |
| --- | --- |
| `source` | camera index (`0`) or video file path |
| `model` | `yolov8n.pt`, or `yolov8n.engine` after export |
| `mode` | `count` or `entrance` |
| `line` | counting line, `[[x1, y1], [x2, y2]]` in 0..1 coords |
| `swap_direction` | flip if in/out are reversed for your camera angle |
| `hands` | start with show of hands on (pose models only) |
| `zone` / `zone_on` | restricted zone corners, `[[x, y], ...]` in 0..1 coords, and whether it starts switched on |
| `conf` / `imgsz` | detection confidence threshold / inference size |
| `headless` | disable the local video window |
| `web` / `web_port` | browser dashboard (live video, controls, JSON `/stats`; MJPEG video for other tools at `/stream`) |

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
src/hands.py     show of hands: raised-hand detection from pose joints
src/zone.py      restricted zone: who is inside, and for how long
src/vlm.py       "Ask the camera": questions, narration and alert rules via llama.cpp
src/web.py       Flask dashboard: MJPEG stream + /stats JSON
scripts/         camera probe, TensorRT export, systemd service file
```

## Ideas for next steps

- Log occupancy over time to SQLite and chart it on the dashboard
- DeepStream pipeline for multi-camera or higher FPS
- Stream detections (JSON over MQTT/UDP) into a UE5 scene for a 3D
  office digital twin
