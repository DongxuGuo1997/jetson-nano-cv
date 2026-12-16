# How it works: a technical walk-through

This is the engineering view of the proof of concept: what runs where, how
one camera frame and one spoken request travel through it, and why each
part is built the way it is. For installing and using it, see
[README.md](README.md) and [JETSON_SETUP.md](JETSON_SETUP.md).

The figures in this document were measured on one board, a Jetson Orin
Nano Super developer kit with a Logitech StreamCam, in December 2026.

## 1. The idea

One small board does four AI jobs at once, with no cloud:

1. **Sees**: finds and follows people in the camera picture, 30 times a second.
2. **Understands pictures**: a small language model answers questions about
   what the camera shows.
3. **Hears**: turns a spoken request into text.
4. **Speaks**: reads the answer out.

Ordinary code sits between the models and does the counting, the rules and
the bookkeeping. The models are never trusted with arithmetic or with
actions.

| Layer | What is used | Runs on |
|---|---|---|
| Board | Jetson Orin Nano Super, 8 GB shared by CPU and GPU (7.2 GB usable), JetPack 7, Python 3.12 | |
| Camera and microphone | Logitech StreamCam over USB, 1280×720 MJPG at 30 fps | |
| Detection and pose | YOLOv8s-pose (Ultralytics), exported to a TensorRT FP16 engine | GPU |
| Tracking | ByteTrack | CPU |
| Language and vision | Qwen3-VL 2B (GGUF, Q4_K_M) served by llama.cpp's `llama-server` | GPU |
| Speech to text | Whisper base.en served by whisper.cpp's `whisper-server` | CPU |
| Text to speech | Piper, voice `en_US-lessac-medium` | CPU |
| Dashboard | Flask, one HTML file, no front-end libraries and no build step | CPU |
| Storage | SQLite, events only | |

## 2. What runs where

```mermaid
flowchart LR
    cam["USB camera + microphone"]
    browser["Browser: dashboard.html"]

    subgraph counter["Counter process: python -m src.app"]
        cap["capture thread: keeps only the newest frame"]
        loop["main loop: YOLOv8-pose + ByteTrack (TensorRT, GPU)"]
        rules["line counter, zone, show of hands"]
        draw["overlay"]
        web["Flask dashboard, port 8080"]
        asst["assistant and voice: sort a request, act, answer"]
        db[("SQLite: events only")]
    end

    llama["llama-server: Qwen3-VL 2B (GPU), port 8090"]
    whisper["whisper-server: Whisper base.en (CPU), port 8092"]
    piper["tts_worker.py: Piper (CPU)"]
    arecord["arecord: one per press of the talk button"]

    cam --> cap --> loop --> rules --> draw --> web
    rules --> db
    web <--> browser
    web --> asst
    asst --> llama
    asst --> db
    loop -. "clean frame" .-> llama
    cam --> arecord --> whisper --> asst
    asst --> piper --> web
```

The counter is one Python process. It starts up to five helper processes
and talks to them over localhost or pipes:

| Process | Started | Talks over | Why a separate process |
|---|---|---|---|
| `llama-server` | when the counter starts, or when the language model is switched on again; stopped after 10 idle minutes | HTTP on 127.0.0.1:8090 | It holds about 2.5 GB. A child can be unloaded completely, and is the first thing the kernel kills if memory runs out (`oom_score_adj` 900), so the counter survives. |
| `whisper-server` | together with the language model | HTTP on 127.0.0.1:8092 | Keeps the model loaded between requests. |
| `tts_worker.py` | together with the language model | stdin and stdout pipes | Piper is installed in its own Python environment, apart from the counter's. |
| `arecord` | on each press of the talk button | a pipe of raw samples | The simplest way to record from ALSA without another Python dependency. |
| `tegrastats` | at start | a pipe of text lines | The board's own tool for power and temperature; needs no root. |

Inside the counter process, threads keep slow things away from the frame
loop:

| Thread | Job |
|---|---|
| main | read a frame, detect, track, count, draw, publish |
| capture drain | reads the camera as fast as it delivers and keeps only the newest frame |
| Flask (one per request) | serves the page, the video and the API |
| telemetry pump | parses `tegrastats` lines |
| workload sampler and GPU watcher | reads `/proc` twice a second and the GPU's load about 40 times a second |
| language model: loader, idle watch, narrator, rule watcher | start and stop `llama-server`, describe people at the door, check the alert rule |
| voice: follower, recording reader | load and unload the speech models with the language model; collect the samples of a recording |

## 3. One frame, start to finish

`main()` in `src/app.py` is a plain loop. For each frame:

1. **Read the newest frame.** `cap.read()` blocks until the capture thread
   has a frame newer than the last one handed out.
2. **Pick up changed settings.** `Runtime` (`src/runtime.py`) holds the
   settings behind a lock with a version number. The loop compares the
   number each frame and rebuilds the line counter only when it changed. A
   requested reset and the change of day are handled here too.
3. **Detect and track.** `model.track(frame, persist=True, classes=[0],
   tracker="bytetrack.yaml")`. The result is a list of
   `(track number, x1, y1, x2, y2)` and, for a pose model, 17 body joints
   per person. A detection the tracker has not confirmed yet has no number
   and is ignored by the rules below.
4. **Apply the rules.** Each person is reduced to one point, the
   bottom-centre of their box, which is roughly where their feet are. That
   point goes to the line counter and to the zone. The joints go to the
   show of hands.
5. **Hand a clean copy to the language model**, if it is switched on. This
   happens before anything is drawn, so the model never sees boxes or
   pixelation.
6. **Draw.** `Overlay.render` draws on the frame in a fixed order: privacy
   pixelation, heatmap, trails, zone, counting line, then skeleton and box
   per person.
7. **Publish.** `Dashboard.publish` stores the frame and the numbers. It
   encodes a JPEG only while at least one browser is watching.

Frame rate and model latency are smoothed with an exponential moving
average (0.9 old, 0.1 new). The loop also times three stages (waiting for
the camera, drawing, publishing) and reports them in the stats.

Measured: 30 frames a second, about 25 ms per frame in the model, with the
GPU about 35% busy and the board drawing about 7 W.

## 4. The parts, and why they are built this way

### 4.1 Camera (`src/capture.py`)

Three problems showed up with a USB camera, each with a fix in the code.

- **5 frames a second at 720p.** Logitech cameras default to uncompressed
  YUYV, which USB 2.0 cannot carry at 30 fps. The capture asks for MJPG.
- **Stuck at 15 fps.** Setting OpenCV's buffer size to 1, the usual advice
  for low latency, leaves the camera nowhere to put the next frame while
  one is being decoded, so it drops every other frame. The buffer size is
  left alone. Low latency comes from `LatestFrameReader` instead: a thread
  that reads continuously and keeps only the newest frame, so a slow
  consumer never builds a backlog.
- **Unplugging the camera ended the program.** `ReconnectingSource` closes
  the source when frames stop, and tries to reopen it every 2 seconds.
  Meanwhile `read()` returns "no frame", the main loop keeps running and
  the dashboard shows "camera disconnected". A detail: an unplugged camera
  can leave the reading thread blocked inside OpenCV for seconds, and
  releasing the capture under it can crash, so the release waits for the
  thread and otherwise leaves the capture to it.

A video file is also accepted as the source, and is rewound at its end,
which is how the counter is developed on a PC without a camera.

### 4.2 Detection and tracking

- **Model.** A YOLOv8 pose model finds people and their body joints in one
  pass, so the skeleton and the show of hands cost no extra model.
- **TensorRT.** `scripts/export_tensorrt.sh` runs `yolo export
  format=engine half=True` on the board. The engine is compiled for that
  GPU and JetPack version and does not work elsewhere. The plain PyTorch
  weights manage roughly 15 to 20 fps on this board; the engine takes about
  25 ms a frame, which leaves GPU time for the language model.
- **Tracker.** Ultralytics' default tracker cost about 45 ms a frame on
  this board; ByteTrack costs about 2 ms. At 30 fps a frame has 33 ms in
  all, so the default tracker alone would not fit.

### 4.3 Counting people at a door (`src/counter.py`, `src/store.py`)

The counting line is two points in 0 to 1 coordinates. For each person the
counter keeps which side of the line their foot point is on, as the sign
of a 2D cross product. A change of side is a crossing. Three rules keep
that honest:

- **Dead band.** Within 2% of the frame from the line a point counts as
  "on the line" and nothing happens.
- **Confirmation.** A crossing counts only after 8 frames in a row on the
  new side (about a quarter of a second). An arm reaching over the line and
  back counts nothing.
- **Forgetting.** A track number unseen for 90 frames is dropped, so a
  number the tracker reuses later does not inherit the old person's side.

Occupancy is entered minus left, never below zero.

Each crossing is one row in SQLite: time, track number, direction,
occupancy. No images. After a restart the totals come back from the rows
since midnight. "Reset counts" writes a marker row, and totals count only
what comes after the latest marker, so nothing is deleted.

### 4.4 Restricted zone (`src/zone.py`)

The zone is a polygon of 3 to 8 corners. Corners clicked in any order are
sorted by angle around their centre, so they always make a simple outline.
A foot point is tested with the standard ray-casting rule. A person counts
as inside after 5 frames in a row in the outline and as gone after 15
frames out of it; someone the tracker loses while inside is reported as
having left. The time each person stays is kept and shown.

### 4.5 Show of hands (`src/hands.py`)

A hand is raised when the wrist is higher than the nose. If the nose is
not visible (the person faces away) the wrist must be above the shoulders
by half the shoulder width. A wrist below its own elbow does not count,
and a joint the model is less than 50% sure of is ignored. The count is
steadied the same way as everything else: 4 frames up to start counting,
12 frames down to stop.

### 4.6 The dashboard (`src/web.py`, `src/dashboard.html`)

- **Server.** Flask's built-in server runs in a background thread of the
  counter process. The main loop and the web threads share one condition
  variable: `publish` stores the newest JPEG and wakes the waiting viewers.
- **Video.** `/video` sends each frame as a 4-byte length followed by the
  JPEG, and the page draws it on a canvas. Plain MJPEG is also served at
  `/stream`, but Safari takes an MJPEG response apart itself and the page's
  script never sees the frames, so the page does not use it.
- **Numbers.** The page asks `/api/state` once a second and redraws from
  that one object: counts, settings, device readings, the language model's
  state, the last requests.
- **Answers that arrive in pieces.** Replies from the models are sent as
  one JSON object per line and the page shows the text as it is generated.
  The first words of a picture question appear after 2 to 4 seconds.
- **The page.** One HTML file with plain JavaScript and SVG charts. Nothing
  to build, nothing to download from the internet, so it also works on a
  network with no way out.
- **Login.** Optional HTTP Basic password, compared in constant time. It
  travels unencrypted, so it keeps casual visitors out and no more.

### 4.7 The language model (`src/vlm.py`)

**Lifecycle.** The model is loaded when the counter starts, five seconds
after the vision model is ready (it takes about 25 seconds), and unloaded
after 10 minutes without use; the dashboard's switch loads it again. The
wait keeps the two from loading together, because "Inside the board"
measures each model's memory by the rise while it loads. `autostart: false`
leaves loading to the switch. The counter polls `/health` until the server
is ready.

**Flags that matter on a Jetson**, following NVIDIA's guidance for memory
shared by CPU and GPU: `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`, all layers on
the GPU (`-ngl 99`), no automatic fitting (`--fit off`), no prompt cache
(`--cache-ram 0`), one request at a time (`--parallel 1`). Without them
llama.cpp is known to fail with NvMap errors.

**Guard rails.**

- One lock (`_busy`) lets only one request reach the model at a time. A
  person's question waits up to 12 seconds for a narration in progress.
- Before each request the board's available memory is checked. Under
  450 MB the model is restarted instead of asked.
- The child is the kernel's first choice if memory runs out.

**Three uses of the same model.**

| Use | Picture sent | Prompt | Limits |
|---|---|---|---|
| A question about the picture | the newest clean frame, JPEG quality 85 | "Answer briefly and factually; never guess who a person is" | 120 tokens |
| Describing a person at the door | a crop around their box, 20% wider and 10% taller | one sentence that must begin with "The person" | 40 tokens; a queue of at most 3 |
| Alert rule ("someone is holding a cup") | the frame reduced to 640 px wide | "Is this true in the image right now? Answer yes or no." | 3 tokens, temperature 0, every 2 seconds |

Two lessons from the prompts. A small model repeats whatever the prompt
presupposes: a prompt that mentioned a doorway made every description say
"entering through a doorway", so the prompt says nothing about doors. And
asking it not to state gender did not work until the sentence was forced
to open with "The person".

For the alert rule, a reduced frame brings one check from about 2.5
seconds to about 0.6. The alert ends only after two "no" answers in a row,
and the same rule is logged at most every 15 seconds.

### 4.8 Requests in plain English (`src/assistant.py`)

The model sorts; code acts.

1. The request goes to the model with a list of nine kinds (count, people,
   device, switch, mode, alert, alert off, look, other). The reply is
   forced into a JSON shape by `llama-server`'s `json_schema` response
   format, so it can only be one of the nine.
2. For kinds that need details, a second request asks for just those, again
   in a forced shape. For a count: which event, and the times mentioned.
3. Ordinary code does the work: counts rows in SQLite, flips a dashboard
   setting, sets the alert rule, or passes the question on with a picture.

Why it is built this way:

- **Two small requests beat one big one.** With a 2B model, asking for the
  kind first and the details second was both faster and more accurate than
  asking for everything at once.
- **The model is poor at time arithmetic, so it does none.** It is good at
  pulling "15:00" out of "after 3 pm". Whether a time was mentioned at all
  (it sometimes invents one), whether it is the start or the end, and what
  "this morning" or "after lunch" mean are decided by a few regular
  expressions in `period()`.
- **Nothing that cannot be undone.** Resetting the counts and moving the
  line are not among the kinds, so no misheard sentence can do either.

A typed request takes 1 to 2.6 seconds. The last ten requests are kept in
memory (what was asked or heard, how it was understood, the answer), which
is how a wrong answer is diagnosed afterwards.

### 4.9 Voice (`src/voice.py`, `src/tts_worker.py`)

One spoken request, step by step:

| Step | What happens | Time |
|---|---|---|
| Press | `POST /api/voice/start`: the board starts `arecord` at 16 kHz mono | |
| Release | `POST /api/voice/stop`: the recording ends (10 s at most) | |
| Checks | Shorter than 0.4 s: "too short". Sound level under 1000: "too quiet". Neither model runs. | instant |
| Speech to text | The samples go to `whisper-server` as a WAV | about 2 s |
| Clean-up | Whisper's notes on sounds ("[BLANK_AUDIO]", "(door closes)") and a sentence written twice are removed | |
| Assistant | Same path as a typed request | 0.5 to 2.2 s |
| Text to speech | The answer goes to the Piper worker, which returns a WAV | 0.1 to 0.5 s |
| Playback | The page fetches the WAV and plays it | |

- **The microphone is the board's, not the browser's.** Browsers allow
  microphone access only on HTTPS pages, and the dashboard is plain HTTP.
  It also keeps the audio on the board.
- **The loudness cut-off exists because Whisper makes up words for
  near-silence.** A quiet room came back as "Thank you." and "Okay." and
  was answered like a request. Clear speech near the camera measured 5000
  to 6000, a quiet room under 800.
- **Whisper runs with half its usual audio window** (`-ac 768`), which
  halves the time per request at the same measured accuracy.
- **The speech models follow the language model**: loaded and unloaded
  with it, since a spoken request is useless without it.

Speech recognition got 39 of 40 test sentences word for word, but those
were synthetic speech. Real voices have been tried only a handful of times.

### 4.10 Board readings and "Inside the board" (`src/telemetry.py`, `src/workload.py`)

`tegrastats` supplies power and temperature twice a second. Everything else
is read from `/proc` and `/sys`, with no root.

Two things could not simply be read, and each took an investigation.

- **GPU load.** The driver's figure covers one instant. Read once or twice
  a second, as `tegrastats` does, it lands on the same moment of each
  camera frame for seconds on end: a steady 35% read anything from 5% to
  70%. The load file is now read about 40 times a second, deliberately out
  of step with 30 frames a second, and averaged.
- **Memory per model.** For a process that uses the GPU, Linux has no
  trustworthy figure on a Jetson. One tool leaves the GPU's memory out
  (0.7 GB), another counts part of it twice (2.8 GB), for a model that
  took 2.1 GB. The driver's own table needs root. So a GPU model is
  measured by how much the board's memory in use rises while it loads,
  less what the other models account for, and afterwards its figure
  follows the changes in the process's own memory. It is an estimate and
  the dashboard marks it "≈". Whatever it gets wrong lands in the
  "system" share, never in another model's.

Each model reports when it works through a small context manager
(`with working(workload, "language", "picture"):`), which is how the panel
can draw a bar for every job and shade the power and load charts behind it.

## 5. The HTTP interface

| Route | What it does |
|---|---|
| `GET /` | the dashboard page |
| `GET /video` | frames for the page: 4-byte length, then JPEG |
| `GET /stream` | the same as MJPEG, for players and tools |
| `GET /snapshot.jpg` | the newest frame |
| `GET /api/state` | everything the page shows, as one object |
| `GET /api/workload` | memory per model, jobs of the last minute, board load |
| `POST /api/settings` | change settings: mode, overlays, line, zone |
| `POST /api/reset` | reset today's counts |
| `POST /api/vlm` | switch the language model on or off |
| `POST /api/ask`, `/api/ask/stream` | a question about the picture |
| `POST /api/watch` | set or clear the alert rule |
| `POST /api/assistant` | a request in plain English |
| `POST /api/voice/start`, `/api/voice/stop` | the talk button down and up |
| `GET /api/voice/audio/<n>` | the latest spoken answer, as WAV |

## 6. What is stored and what is not

| Kept on disk | Kept in memory only | Never kept |
|---|---|---|
| Crossing and zone events: time, track number, direction, occupancy | The last 15 minutes of counts; the last 30 events with the model's one-line description of the person; the last 10 requests as text; the latest spoken answer | Camera frames and recordings |

Frames and audio go to the models over localhost and are dropped
afterwards. The helper programs write their own logs to `data/vlm.log` and
`data/voice.log`, overwritten at each start; on this board they held
start-up messages and timings, and no request text. Nothing leaves the board except what a browser on the network
asks for. A track number says "the same box as a moment ago"; it is not an
identity and is reused.

## 7. Measured on the board

| | Figure |
|---|---|
| Counting | 30 frames a second, about 25 ms per frame in the model |
| Power | about 7 W counting; 15 to 17 W while the language model answers about a picture |
| GPU | about 35% busy counting; 100% for the 3 to 5 s of a picture question |
| Memory (7.2 GB usable) | system 1.9 GB, vision 1.0 GB, language model 2.3 to 2.8 GB, speech 0.3 to 0.5 GB; 1.2 to 1.5 GB free with everything loaded |
| Language model loads in | 22 to 28 s |
| Typed request | 1 to 2.6 s |
| Question about the picture | first words after 2 to 4 s, done in 3 to 5.5 s |
| Spoken request | answer on screen after 2.7 to 4.4 s, spoken 0.1 to 0.5 s later |
| Alert rule check | about 0.6 s, every 2 to 3 s |

The counter stayed at 30 frames a second while the other models worked.

## 8. How it was built, in order

The repository's history, step by step.

1. **Counter.** YOLOv8 + ByteTrack + a line, developed on a PC with a
   video file, then moved to the Jetson.
2. **Dashboard, and the 15 fps cap.** The camera was delivering half its
   frames; the cause was the buffer size of 1 (section 4.1).
3. **Service.** A systemd user service, so the counter runs without a
   terminal and is started and stopped with one command.
4. **Pose.** The detection model was swapped for the pose model, which
   gave the skeleton. An optional dashboard password was added.
5. **Ask the camera.** llama.cpp built on the board, Qwen3-VL 2B, run as a
   child process that is loaded on demand.
6. **Narration, presentation view, crossing confirmation.** A box
   flickering at the line had logged an "out" and an "in" in the same
   second; the confirmation rule of section 4.3 ended that.
7. **Reconnecting camera and streamed answers.**
8. **Canvas video.** The page reads the frames itself and draws them on a
   canvas, in place of an MJPEG `<img>`.
9. **Show of hands, restricted zone, alert rules.**
10. **Assistant and voice.** Plain-English requests, then whisper.cpp and
    Piper for hold-to-talk.
11. **Inside the board.** The panel that shows what each model costs,
    with the two measurement problems of section 4.10.
12. **Quiet recordings, tests, pre-demo check.**

## 9. How it is checked

- `python3 -m unittest` runs 76 checks in under a second, with no camera,
  GPU or board. The rules (line, zone, hands), the assistant with a
  stand-in model, the voice cut-off with a stand-in microphone, and the
  memory figures on a simulated board.
- `python3 scripts/check_board.py` asks a running board whether it is
  ready: camera, speed, models load, a typed request of every kind does
  what it should, the microphone opens, no errors in the log. 34 checks,
  about two minutes.

Neither checks how accurate the models are. Counting accuracy at a real
door with several people has not been measured.

## 10. Limits, and what a product would need

- **One camera, one board.** Nothing here manages a fleet or updates boards
  remotely.
- **Flask's development server, plain HTTP.** Fine on a trusted network
  for a demo; a product needs a real server and TLS.
- **Settings changed in the dashboard are forgotten at restart**,
  including the line and the zone. Only `config.yaml` persists.
- **Counts are per day.** There is no history view and "yesterday" is
  refused.
- **A 2B model is wrong now and then**, more often for small or dark
  objects. The alert rule shows the idea; it is not a safety system.
- **English only**, for requests and for speech.
- **Memory per GPU model is an estimate** (section 4.10).
- **The TensorRT engine is tied to the board and JetPack version** that
  built it.
- **Not measured:** counting accuracy with several people, speech
  recognition with real voices in a busy room.
