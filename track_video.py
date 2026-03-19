"""
Drone Video Tracking — YOLO detection + OpenCV TrackerMIL
Kullanım: python3 track_video.py
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import time

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best.pt"
VIDEO_PATH = BASE_DIR / "12625471_1440_2560_30fps.mp4"
OUTPUT_PATH = BASE_DIR / "tracked_output.mp4"

CONF_THRESH = 0.30
DETECT_EVERY = 5        # Her 5 frame'de YOLO, arada tracker
IMGSZ = 640
DISPLAY_SCALE = 0.35    # Ekranda gösterim ölçeği (2560px çok büyük)

COLORS = [
    (0, 255, 0), (0, 180, 255), (255, 60, 0),
    (255, 255, 0), (180, 0, 255), (0, 255, 180),
]


def yolo_detect(model, frame):
    results = model(frame, imgsz=IMGSZ, conf=CONF_THRESH, verbose=False)[0]
    boxes, confs = [], []
    for box, conf in zip(results.boxes.xyxy.cpu().numpy(),
                         results.boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = map(int, box)
        boxes.append((x1, y1, x2 - x1, y2 - y1))
        confs.append(float(conf))
    return boxes, confs


def clamp_bbox(bbox, W, H):
    x, y, w, h = bbox
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return (x, y, w, h)


def draw_box(frame, bbox, tid, conf, color):
    x, y, w, h = [int(v) for v in bbox]
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    label = f"Drone #{tid}  {conf:.0%}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y - th - 8), (x + tw + 4, y), color, -1)
    cv2.putText(frame, label, (x + 2, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


def draw_hud(frame, frame_idx, total, n_drones, fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    info = f"Frame {frame_idx}/{total}  |  Drones: {n_drones}  |  {fps:.1f} FPS"
    cv2.putText(frame, info, (10, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def main():
    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, fps_in, (W, H))

    print(f"Video  : {VIDEO_PATH.name}")
    print(f"Boyut  : {W}x{H}  {fps_in:.1f}fps  {total} frame (~{total/fps_in:.1f}s)")
    print(f"Çıktı  : {OUTPUT_PATH}")
    print(f"YOLO her {DETECT_EVERY} frame'de çalışır, arada TrackerMIL\n")

    trackers = []   # [(cv2.Tracker, track_id, conf)]
    next_id = 0
    f_idx = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        vis = frame.copy()

        # YOLO detection
        if f_idx % DETECT_EVERY == 0:
            boxes, confs = yolo_detect(model, frame)
            trackers = []
            for bbox, conf in zip(boxes, confs):
                bbox = clamp_bbox(bbox, W, H)
                try:
                    t = cv2.TrackerMIL_create()
                    t.init(frame, bbox)
                    trackers.append((t, next_id, conf))
                    next_id += 1
                except cv2.error:
                    pass

        # Tracker güncelle & çiz
        alive = []
        for t, tid, conf in trackers:
            ok, bbox = t.update(frame)
            if ok:
                color = COLORS[tid % len(COLORS)]
                draw_box(vis, bbox, tid, conf, color)
                alive.append((t, tid, conf))
        trackers = alive

        elapsed = time.time() - t0
        proc_fps = (f_idx + 1) / elapsed if elapsed > 0 else 0
        draw_hud(vis, f_idx + 1, total, len(trackers), proc_fps)

        writer.write(vis)

        # Ekranda önizleme (opsiyonel)
        preview = cv2.resize(vis, (int(W * DISPLAY_SCALE), int(H * DISPLAY_SCALE)))
        cv2.imshow("Drone Tracking", preview)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Kullanıcı durdurdu.")
            break

        f_idx += 1
        if f_idx % 30 == 0:
            print(f"  {f_idx}/{total} frame  ({proc_fps:.1f} fps)  drones: {len(trackers)}")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - t0
    print(f"\nTamamlandı! {f_idx} frame, {elapsed:.1f}s ({f_idx/elapsed:.1f} fps ort.)")
    print(f"Çıktı video: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
