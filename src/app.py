"""Office person counter: YOLOv8n detection + ByteTrack + line crossing.

Run from the repo root:

    python -m src.app --config config.yaml

Press q or ESC in the video window to quit (Ctrl-C when headless).
"""

import argparse
import signal
import time
from datetime import date

import cv2
import yaml
from ultralytics import YOLO

try:
    from src.assistant import Assistant
    from src.capture import open_source
    from src.counter import LineCounter
    from src.hands import HandCounter
    from src.overlay import Overlay
    from src.runtime import Runtime
    from src.store import EventStore
    from src.telemetry import Telemetry, device_name
    from src.vlm import VLM
    from src.voice import Voice
    from src.web import Dashboard
    from src.workload import Workload
    from src.zone import ZoneWatch
except ImportError:  # run directly as `python src/app.py`
    from assistant import Assistant
    from capture import open_source
    from counter import LineCounter
    from hands import HandCounter
    from overlay import Overlay
    from runtime import Runtime
    from store import EventStore
    from telemetry import Telemetry, device_name
    from vlm import VLM
    from voice import Voice
    from web import Dashboard
    from workload import Workload
    from zone import ZoneWatch

WHITE = (240, 240, 240)
VISION_READY_FRAMES = 60    # by then the vision model is loaded and its memory has stopped growing
# The language model, when it starts by itself (`autostart`), waits this long
# after the vision model is ready: "Inside the board" measures a model's
# memory by the rise while it loads, so the two must not load together.
VLM_START_AFTER_S = 5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", help="override video source (camera index or file)")
    p.add_argument("--mode", choices=["count", "entrance"], help="override mode")
    p.add_argument("--headless", action="store_true", help="disable the video window")
    p.add_argument("--max-frames", type=int, default=0,
                   help="stop after N frames (0 = run forever)")
    return p.parse_args()


def load_config(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.source is not None:
        cfg["source"] = args.source
    if args.mode is not None:
        cfg["mode"] = args.mode
    if args.headless:
        cfg["headless"] = True
    return cfg


def is_pose_model(name):
    return "-pose" in str(name)


def track_people(model, frame, cfg):
    """Run detect+track on one frame; returns (people, keypoints).

    people is a list of (track_id, x1, y1, x2, y2); track_id is None when
    the tracker has not confirmed the detection yet. keypoints is None for
    a plain detection model, or for a pose model an array of shape
    (len(people), 17, 3) holding x, y, confidence per COCO body joint.
    """
    results = model.track(frame, persist=True, classes=[0],
                          conf=cfg.get("conf", 0.35),
                          imgsz=cfg.get("imgsz", 640), verbose=False,
                          tracker=cfg.get("tracker", "bytetrack.yaml"))
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return [], None
    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
    people = [(tid, *map(int, box)) for tid, box in zip(ids, xyxy)]
    kpts = results[0].keypoints
    if kpts is None or kpts.data is None or len(kpts.data) != len(people):
        return people, None
    return people, kpts.data.cpu().numpy()


def make_counter(settings, entered=0, exited=0):
    counter = LineCounter(settings["line"], settings["swap_direction"],
                          confirm_frames=settings.get("confirm_frames", 8))
    counter.entered, counter.exited = entered, exited
    return counter


def draw_banner(frame, stats):
    """Stats strip for the local video window (the dashboard has its own)."""
    banner = "   ".join(f"{k}: {v}" for k, v in stats.items()
                        if k in ("people", "fps", "in", "out", "occupancy"))
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(frame, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2)


def _terminate(signum, frame):
    raise KeyboardInterrupt   # run the normal shutdown path on `systemctl stop`


def main():
    signal.signal(signal.SIGTERM, _terminate)
    args = parse_args()
    cfg = load_config(args)
    headless = cfg.get("headless", False)

    telemetry = Telemetry()
    telemetry.start()
    # before the vision model is loaded: it measures the memory that takes
    workload = Workload(telemetry)

    model_name = cfg.get("model", "yolov8n.pt")
    pose = is_pose_model(model_name)
    model = YOLO(model_name, task="pose" if pose else "detect")
    cap, is_file = open_source(cfg)

    runtime = Runtime(cfg)
    settings, version = runtime.get()
    db_path = cfg.get("db_path", "data/counter.db")
    store = EventStore(db_path)
    counter = make_counter(settings, *store.totals_today())
    overlay = Overlay()
    vlm = VLM.from_config(cfg)
    # typed and spoken requests; both lean on the language model
    assistant = Assistant(vlm, runtime, db_path, telemetry, pose) if vlm else None
    voice = Voice.from_config(cfg, vlm)
    # the "Inside the board" panel follows each model's process and its work
    if vlm is not None:
        vlm.workload = workload
        workload.track("language", vlm.pid, lambda: vlm.state()["status"] == "loading")
    if voice is not None:
        voice.workload = workload
        workload.track("hearing", lambda: voice.pid("stt"))
        workload.track("voice", lambda: voice.pid("tts"))
    workload.start()

    dashboard = None
    if cfg.get("web", False):
        dashboard = Dashboard(cfg.get("web_port", 8080), runtime, telemetry, info={
            "device": device_name(),
            "model": model_name,
            "pose": pose,
            "runtime": "TensorRT" if model_name.endswith(".engine") else "PyTorch",
            "tracker": cfg.get("tracker", "bytetrack.yaml").removesuffix(".yaml"),
        }, events=store.recent(), password=cfg.get("web_password"), vlm=vlm,
            assistant=assistant, voice=voice, workload=workload)
        dashboard.start()
        if vlm is not None:       # a watch rule became true: put it in the activity log
            vlm.on_alert = lambda rule: dashboard.add_event(
                {"ts": time.time(), "id": None, "dir": "alert", "text": rule})

    hand_counter = HandCounter() if pose else None
    zone, zone_key = None, None       # ZoneWatch while the restricted zone is on
    fps, infer_ms, frames = 0.0, 0.0, 0
    stage_ms = {}
    seen = set()                      # track numbers seen since start / reset
    today = date.today()
    camera_ok = True
    last_loop = last_log = last_sample = time.monotonic()
    vlm_start_at = None         # when to switch the language model on by itself
    try:
        while True:
            t_read = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                if is_file:  # loop test footage forever
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                # camera unplugged or not there yet: cap keeps trying to
                # reopen it (and paces this loop); tell the dashboard
                if camera_ok:
                    camera_ok = False
                    if dashboard:
                        dashboard.set_camera(False)
                continue
            if not camera_ok:
                camera_ok = True
                last_loop = time.monotonic()
                if dashboard:
                    dashboard.set_camera(True)

            # settings changed from the dashboard since the last frame?
            new_settings, new_version = runtime.get()
            if new_version != version:
                settings, version = new_settings, new_version
                counter = make_counter(settings, counter.entered, counter.exited)
            if runtime.take_reset():
                store.reset()
                counter = make_counter(settings)
                overlay.clear()
                seen.clear()
                zone_key = None       # anyone still in the zone is reported afresh
                if dashboard:
                    dashboard.clear()
            if date.today() != today:  # totals and the activity log are per day
                today = date.today()
                counter = make_counter(settings)
                if dashboard:
                    dashboard.new_day()
            entrance = settings["mode"] == "entrance"
            # rebuilt only when the zone itself changes, so other settings
            # do not make it forget who is inside
            key = (settings["zone_on"], str(settings["zone"]))
            if key != zone_key:
                zone_key = key
                zone = ZoneWatch(settings["zone"]) if settings["zone_on"] else None

            start = time.monotonic()
            people, keypoints = track_people(model, frame, cfg)
            now = time.monotonic()
            infer_ms = 0.9 * infer_ms + 0.1 * (now - start) * 1000 if infer_ms else (now - start) * 1000
            fps = 0.9 * fps + 0.1 / max(now - last_loop, 1e-6)
            last_loop = now

            h, w = frame.shape[:2]
            seen.update(tid for tid, *_ in people if tid is not None)
            stats = {"people": len(people), "fps": round(fps, 1),
                     "infer_ms": round(infer_ms, 1), "seen": len(seen),
                     "frames": frames + 1, "mode": settings["mode"], "ms": stage_ms}
            if entrance:
                for tid, x1, y1, x2, y2 in people:
                    if tid is None:
                        continue
                    # bottom-center of the box ~= where the feet are
                    event = counter.update(tid, (x1 + x2) / 2 / w, y2 / h)
                    if event:
                        record = store.add(tid, event, counter.occupancy)
                        if dashboard:
                            dashboard.add_event(record)
                            if vlm is not None and settings.get("narrate", True):
                                # frame is still clean here (overlays come later)
                                vlm.narrate(frame, (x1, y1, x2, y2), event,
                                            lambda text, r=record: dashboard.caption(r, text))
                        print(f"[{time.strftime('%H:%M:%S')}] #{tid} went {event} "
                              f"(occupancy {counter.occupancy})")
                counter.next_frame()
            stats.update({"in": counter.entered, "out": counter.exited,
                          "occupancy": counter.occupancy})

            raised = None
            if hand_counter is not None and settings.get("hands"):
                raised = hand_counter.update(people, keypoints)
                stats["hands"] = sum(1 for r in raised if r is not None)

            if zone is not None:
                for tid, x1, y1, x2, y2 in people:
                    if tid is None:
                        continue
                    change = zone.update(tid, (x1 + x2) / 2 / w, y2 / h, now)
                    if change is None:
                        continue
                    kind, seconds = change
                    if kind == "enter":
                        record = {"ts": time.time(), "id": tid, "dir": "zone_in"}
                        # logged so "how many times today?" can be answered
                        store.add(tid, "zone_in", counter.occupancy, record["ts"])
                        if dashboard and vlm is not None and settings.get("narrate", True):
                            vlm.narrate(frame, (x1, y1, x2, y2), "zone",
                                        lambda text, r=record: dashboard.caption(r, text))
                    else:
                        record = {"ts": time.time(), "id": tid, "dir": "zone_out",
                                  "dwell": round(seconds)}
                    if dashboard:
                        dashboard.add_event(record)
                    print(f"[{time.strftime('%H:%M:%S')}] #{tid} zone {kind}")
                for tid, seconds in zone.next_frame(now):
                    if dashboard:
                        dashboard.add_event({"ts": time.time(), "id": tid,
                                             "dir": "zone_out", "dwell": round(seconds)})
                stats["zone"] = {"inside": zone.count, "longest_s": int(zone.longest(now))}

            if vlm is not None and vlm.wants_frames:
                vlm.set_frame(frame.copy())   # clean frame, before overlays
            t_draw = time.monotonic()
            overlay.update(people, w, h)
            overlay.render(frame, people, settings, counter if entrance else None,
                           keypoints, raised, zone, now)
            t_pub = time.monotonic()
            if dashboard:
                if now - last_sample >= 1.0:
                    dashboard.sample(len(people), counter.occupancy)
                    last_sample = now
                dashboard.publish(frame, stats)
            # where the frame's time went (reported with the next frame's stats):
            # waiting for the camera, drawing overlays, encoding for the dashboard
            stage_ms = {"wait": round((start - t_read) * 1000, 1),
                           "draw": round((t_pub - t_draw) * 1000, 1),
                           "publish": round((time.monotonic() - t_pub) * 1000, 1)}

            if not headless:
                draw_banner(frame, stats)
                cv2.imshow("Office Person Counter", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            elif now - last_log > 30:
                print(" ".join(f"{k}={v}" for k, v in stats.items()))
                last_log = now

            frames += 1
            if frames == VISION_READY_FRAMES:
                workload.vision_ready()
                if vlm is not None and vlm.autostart:
                    vlm_start_at = now + VLM_START_AFTER_S
            if vlm_start_at is not None and now >= vlm_start_at:
                vlm_start_at = None
                vlm.start()
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        telemetry.stop()
        workload.stop()
        if voice is not None:
            voice.stop()
        if vlm is not None:
            vlm.stop()
        store.close()
        cv2.destroyAllWindows()
        print(f"processed {frames} frames")


if __name__ == "__main__":
    main()
