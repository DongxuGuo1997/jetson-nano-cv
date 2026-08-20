"""Office person counter: YOLOv8n detection + ByteTrack + line crossing.

Run from the repo root:

    python -m src.app --config config.yaml

Press q or ESC in the video window to quit (Ctrl-C when headless).
"""

import argparse
import time

import cv2
import yaml
from ultralytics import YOLO

try:
    from src.capture import open_source
    from src.counter import LineCounter
    from src.web import Dashboard
except ImportError:  # run directly as `python src/app.py`
    from capture import open_source
    from counter import LineCounter
    from web import Dashboard

GREEN = (80, 220, 80)
YELLOW = (60, 220, 240)
WHITE = (240, 240, 240)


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


def track_people(model, frame, cfg):
    """Run detect+track on one frame; returns a list of (track_id, x1, y1, x2, y2).

    track_id is None when the tracker has not confirmed the detection yet.
    """
    results = model.track(frame, persist=True, classes=[0],
                          conf=cfg.get("conf", 0.35),
                          imgsz=cfg.get("imgsz", 640), verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
    return [(tid, *map(int, box)) for tid, box in zip(ids, xyxy)]


def annotate(frame, people, counter, stats):
    h, w = frame.shape[:2]
    for tid, x1, y1, x2, y2 in people:
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
        if tid is not None:
            cv2.putText(frame, f"#{tid}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
    if counter is not None:
        p1 = (int(counter.x1 * w), int(counter.y1 * h))
        p2 = (int(counter.x2 * w), int(counter.y2 * h))
        cv2.line(frame, p1, p2, YELLOW, 2)
    banner = "   ".join(f"{k}: {v}" for k, v in stats.items())
    cv2.rectangle(frame, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(frame, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2)


def main():
    args = parse_args()
    cfg = load_config(args)
    entrance = cfg.get("mode", "entrance") == "entrance"

    model = YOLO(cfg.get("model", "yolov8n.pt"), task="detect")
    cap, is_file = open_source(cfg)
    counter = LineCounter(cfg["line"], cfg.get("swap_direction", False)) if entrance else None
    dashboard = None
    if cfg.get("web", False):
        dashboard = Dashboard(cfg.get("web_port", 8080))
        dashboard.start()

    fps, frames, last_log = 0.0, 0, time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_file:  # loop test footage forever
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("camera read failed, retrying...")
                time.sleep(0.5)
                continue

            start = time.monotonic()
            people = track_people(model, frame, cfg)
            fps = 0.9 * fps + 0.1 / max(time.monotonic() - start, 1e-6)

            stats = {"people": len(people), "fps": round(fps, 1)}
            if entrance:
                h, w = frame.shape[:2]
                for tid, x1, y1, x2, y2 in people:
                    if tid is None:
                        continue
                    # bottom-center of the box ~= where the feet are
                    event = counter.update(tid, (x1 + x2) / 2 / w, y2 / h)
                    if event:
                        print(f"[{time.strftime('%H:%M:%S')}] #{tid} went {event} "
                              f"(occupancy {counter.occupancy})")
                counter.next_frame()
                stats.update({"in": counter.entered, "out": counter.exited,
                              "occupancy": counter.occupancy})

            annotate(frame, people, counter, stats)
            if dashboard:
                dashboard.publish(frame, stats)

            if not cfg.get("headless", False):
                cv2.imshow("Office Person Counter", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            elif time.monotonic() - last_log > 5:
                print(" ".join(f"{k}={v}" for k, v in stats.items()))
                last_log = time.monotonic()

            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"processed {frames} frames")


if __name__ == "__main__":
    main()
