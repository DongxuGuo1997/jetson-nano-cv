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

How it is built, part by part, and why: [TECHNICAL.md](TECHNICAL.md).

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
- **Inside the board** (on a Jetson): what each model costs in memory, and
  when each one worked during the last minute. See
  [Inside the board](#inside-the-board-what-each-model-costs).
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
  the zone on the floor. The activity log's zone lines are kept in memory
  only; each entry into the zone is also written to the event log (time and
  track number), so the assistant can say how often it happened today.

If the camera is unplugged (or missing at start), the counter keeps
running, the dashboard shows "Camera disconnected", and it picks the camera
up again when it is plugged back in.

Crossings and entries into the restricted zone are logged to
`data/counter.db` (time, track number, what happened — never images), so
today's totals survive a restart. The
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

- The model is loaded when the counter starts, a few seconds after the
  camera's first pictures (about 30 s), and unloaded after `idle_minutes`
  without a request; the dashboard's switch turns it on again. With
  `autostart: false` in the `vlm:` block it is loaded only when switched
  on in the dashboard. It takes roughly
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
  D describe the scene, W inside the board, V show of hands, Z restricted
  zone, P privacy blur, H heatmap, S skeleton, Esc exit; with voice set up,
  hold Space to talk.
- The model sees the clean camera frame (even when privacy blur is on in
  the dashboard), on the device only; frames are not stored.

## Ask or tell it in plain English (the assistant)

With the language model on, the box in the "Ask the camera" card takes any
request, not only questions about the picture:

| You type (or say) | What happens |
| --- | --- |
| "How many people came in today?" · "How many left after 3 pm?" · "How many came in during the last hour?" · "How many times did someone step into the restricted zone?" | counted from the event log |
| "How many people are inside?" · "Is the room empty?" | the counter's current numbers |
| "How hot is the board?" · "How much power are you using?" | the device panel's readings |
| "Turn on privacy blur" · "Hide the skeletons" · "Start a show of hands" · "Turn the restricted zone on" | the same switches as the buttons |
| "Switch to headcount mode" | changes the counting mode |
| "Alert me when someone is holding a cup" · "Stop watching" | sets or clears the alert rule |
| "What can you see?" · "Is there a cup on the table?" | a question about the picture, as before |

How it works (`src/assistant.py`): the language model is asked two small
things, first which kind of request this is, then that kind's details (which
event, which times, which switch). llama-server forces each reply into a
fixed JSON shape, so it always parses. Ordinary code then does the work and
words the answer; times ("after 3 pm", "this morning", "in the last hour")
are worked out in code too. The model never runs anything itself and can
only choose among these kinds. Resetting the counts and moving the counting
line are deliberately not among them.

Under each answer the page shows what was understood ("Understood as:
Count · left · since 15:00"), so a wrong reading is visible.

Measured on the Orin Nano with Qwen3-VL 2B: of 58 phrasings the model had
not been shown, 57 were understood correctly, kind and details (as were all
16 phrasings that appear in its prompts). A typed request takes 0.6 to
2.6 s; a question about the picture 4 to 5 s. It is a 2B model: expect it
to misread a request now and then.

Things to know:

- English only, and counts are for today only ("yesterday" is refused).
- `POST /api/assistant {"text": "..."}` returns one JSON object per line:
  `{"understood": ...}`, pieces of a streamed answer as `{"delta": ...}`,
  then a final object with `"done"` and the `"answer"`, or with `"error"`.
  On a Jetson one more line follows, `{"peak_w": ...}`: the most power the
  board drew while it worked on the request.
- The ready-made buttons ("Describe the scene") skip the sorting step and
  go straight to the picture.
- The last ten requests are kept in memory as text (what was asked or
  heard, how it was understood, the answer, and for a spoken one the
  recording's length and sound level) and listed under `assistant.recent`
  in `GET /api/state`. That is where to look when a request went wrong.
  They are gone when the counter restarts; nothing is written to disk.

## Talk to it (optional voice)

With a `voice:` block in `config.yaml` as well, the card gets a **Hold to
talk** button. Hold it, wait for "Listening", ask out loud, let go. The
board records from its own microphone (a USB camera usually has one), turns
the speech into text, handles it like a typed request, and speaks the
answer, which the browser plays. In the presentation view, hold the space
bar instead. Everything runs on the device; no audio leaves it, and a
recording is never written to disk (it stays in memory until it has been
turned into text).

Speech-to-text is [whisper.cpp](https://github.com/ggml-org/whisper.cpp)'s
`whisper-server` with the small English model; text-to-speech is
[Piper](https://github.com/OHF-Voice/piper1-gpl). Both run on the CPU, so
the GPU stays with the counter and the language model. Setup on the Jetson
(no sudo, about 5 minutes, 0.5 GB of disk):

```bash
# speech-to-text: a CPU build of whisper.cpp and its English "base" model (141 MB)
cd ~/llm && export PATH=$HOME/llm/venv/bin:$PATH     # cmake, from the set-up above
git clone --depth 1 https://github.com/ggml-org/whisper.cpp && cd whisper.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_TESTS=OFF
cmake --build build -j4 --target whisper-server
bash models/download-ggml-model.sh base.en

# text-to-speech: Piper in a virtual environment of its own, and one voice (60 MB)
mkdir -p ~/llm/voice && cd ~/llm/voice
python3 -m venv venv && venv/bin/pip install piper-tts
venv/bin/python -m piper_tts.download_voices en_US-lessac-medium

arecord -l      # the microphone must be listed here (alsa-utils; user in the audio group)
```

Then uncomment the `voice:` block in `config.yaml` and restart the counter.
Piper gets its own environment so that installing it cannot disturb the
counter's packages; the counter starts it as a helper process
(`src/tts_worker.py`).

Measured on the Orin Nano, with the counter and the language model running:

- From letting go of the button, a count or a command is answered on screen
  after 2.7 to 4.4 s (3.4 s on average) and spoken 0.1 to 0.5 s later: about
  2.1 s to turn the speech into text, 0.5 to 2.2 s to understand and act,
  and 0.1 to 0.5 s to make the speech. A question about the picture takes about
  7 s. The counter stayed at 30 fps throughout.
- The speech models take about 320 MB of memory and are loaded and unloaded
  together with the language model. With everything loaded, about 1.5 GB of
  the 8 GB was still free.
- Speech recognition got 39 of 40 test sentences word for word (clean,
  with background noise, quiet and distant, and starting late), and
  returned nothing for silence and plain noise. **Those sentences were
  synthetic speech.** Expect real voices, accents and a busy room to do
  worse; that has not been measured.

Things to know:

- The microphone is the board's, not the browser's: browsers allow
  microphone access only on HTTPS pages, and the dashboard is plain HTTP.
  So speak towards the camera, not the laptop.
- The answer is played by the browser showing the dashboard (the board has
  no speaker). Browsers only let a page make sound after a click or key
  press on it, which holding the button is.
- A recording is at most 10 seconds. Whisper is run with half its usual
  audio window (`AUDIO_CTX` in `src/voice.py`), which halves the time per
  request at the same measured accuracy.
- English only. `mic: auto` picks the first USB microphone; set an ALSA
  name from `arecord -L` to use another.
- Speak up. A recording whose sound level is under `min_level` (1000 unless
  set in the `voice:` block) is answered with "That was too quiet" and
  never reaches the models, because Whisper makes up words for
  near-silence: a quiet room came back as "Thank you." and "Okay.". Clear
  speech near the camera measured 5000 to 6000 and a room with nobody
  speaking 200 to 550. Each spoken request's level is listed under
  `assistant.recent` in `GET /api/state`, which is where to look before
  changing the setting.
- Licences: whisper.cpp is MIT. Piper is GPL-3.0; it is installed
  separately and is not part of this repository. Piper voices carry the
  terms of the recordings they were trained on, so check the voice's model
  card before using one outside a demo.
- `POST /api/voice/start` starts recording and `POST /api/voice/stop` ends
  it and returns the same lines as `/api/assistant`, with `{"heard": ...}`
  first and `{"audio": "/api/voice/audio/<n>"}` (a WAV) after the answer.

## Inside the board (what each model costs)

On a Jetson the dashboard has a panel that shows the workload of each
model: the vision model that counts, the language model, speech-to-text and
the voice. It is at the bottom of the page. In the presentation view press
**W** to bring it up under a smaller video (`/#present-inside` opens that
layout directly).

- **Memory.** One bar for the board's whole memory, with a block for each
  holder: the system, vision, the language model, speech, and what is free.
  The language model's block grows as it loads.
- **The last minute.** A lane per model with a bar for each time it worked.
  Under the lanes, on the same time axis: the board's power draw, the load
  of its graphics processor (GPU) and of its processor (CPU). A shaded band
  marks when a model worked, so a bump in power can be traced to its cause.
  Hover for the readings at any moment; "Show as table" lists the figures.
- **Under each answer**, the most power the board drew while it worked on
  the request ("peak 15.2 W").

Measured on a Jetson Orin Nano Super (7.2 GB of memory usable) with
YOLOv8s-pose, Qwen3-VL 2B, Whisper base.en and a Piper voice:

| | Memory | While it works |
|---|---|---|
| System and everything else | about 1.9 GB | |
| Vision (counting, always on) | about 1.0 GB | GPU about 35% busy, board at about 7 W |
| Language model | about 2.3 GB when loaded, 2.6 to 2.8 GB once it has answered questions about pictures | GPU at 100% for the 3 to 5 s of a question about the picture, board at 15 to 17 W; 10 to 15 W for a request without a picture |
| Speech-to-text and voice | 0.3 GB when loaded, 0.5 GB once used | processor at about 85% for the 2 s of speech-to-text; board at about 10 W |
| Free with everything loaded | 1.2 to 1.5 GB | |

How it is measured, and what it cannot tell:

- A model on the GPU has no trustworthy memory figure per program on a
  Jetson: one tool leaves out the memory the GPU holds and another counts
  part of it twice (0.7 and 2.8 GB for a model that took 2.1 GB). So such
  a model is measured by how much the board's memory in use rose while it
  loaded, and from then on its figure follows the changes in the program's
  own memory. These figures are marked "≈". Whatever the estimate gets
  wrong ends up in "System and everything else", never in another model.
- "In use" is total memory less what Linux reports as available, so file
  cache that can be dropped counts as free.
- The GPU's load is for the whole board. How much of it each model takes is
  not reported; the lanes show which model was working at the time.
- The GPU's load is read about 40 times a second and averaged. A reading
  every half second or second, which is what `tegrastats` takes, lands on
  the same moment of each camera frame for seconds on end: a steady 35%
  then reads anything from 5% to 70%. The dashboard's "GPU load" tile uses
  the averaged figure too.
- The panel costs the counter nothing measurable: it stayed at 30 frames a
  second.
- `GET /api/workload` returns everything the panel draws (see
  `src/workload.py`). It answers 404 on a machine without `/proc`.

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

## Checking it works

Two commands, neither of which needs anything installed.

**After changing the code**, on any computer:

```bash
python3 -m unittest
```

runs the checks in `tests/` in under a second. They need no camera, GPU or
board: the line counter, the restricted zone and the show of hands are fed
points by hand, the assistant gets a stand-in for the language model, voice
a stand-in microphone, and the memory figures a simulated board. They cover
the rules that decide what the dashboard shows, not the models themselves.

**Before a demo**, with the counter running:

```bash
python3 scripts/check_board.py                        # on the board
python3 scripts/check_board.py http://<board>:8080    # or from a laptop
```

takes about two minutes and prints a line per check: camera connected,
counting at speed, the language and speech models load, a typed request of
every kind does what it should, the microphone opens (it records for one
second), and, when run on the board, no errors in the service's log. It
puts back the settings it changed and never touches the counts. The
language model is left switched on.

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
| `vlm` | optional block: the language model for "Ask the camera" and the assistant |
| `voice` | optional block: talking to the assistant (needs `vlm`) |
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
src/assistant.py requests in plain English: sorts them with the model, then acts
src/voice.py     talking to it: microphone, whisper.cpp, Piper
src/tts_worker.py  the Piper helper process started by voice.py
src/workload.py  "Inside the board": memory per model, when each worked, board load
src/web.py       Flask dashboard: MJPEG stream + /stats JSON
scripts/         camera probe, TensorRT export, systemd service file,
                 check_board.py (is a running board ready for a demo?)
tests/           checks that run anywhere: python3 -m unittest
```

## Ideas for next steps

- Log occupancy over time to SQLite and chart it on the dashboard
- DeepStream pipeline for multi-camera or higher FPS
- Stream detections (JSON over MQTT/UDP) into a UE5 scene for a 3D
  office digital twin
