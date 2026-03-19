"""
Drone Tracking — YOLO detection + OpenCV TrackerMIL
Dataset'teki her variant dizisini (img1..img5) bir video sekansı gibi işler.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best.pt"
IMG_DIR = BASE_DIR / "Airport_Drone_Dataset" / "images"
OUTPUT_DIR = BASE_DIR / "tracking_output"
OUTPUT_DIR.mkdir(exist_ok=True)

CONF_THRESH = 0.25
DETECT_EVERY = 2       # Her 2 frame'de bir YOLO çalıştır
IMGSZ = 640

COLORS = [(0, 255, 0), (0, 128, 255), (255, 0, 128), (255, 255, 0), (0, 255, 255)]


def group_sequences(img_dir: Path) -> dict:
    """Görüntüleri variant bazında grupla: var_006 -> [img1, img2, ...]"""
    seqs = defaultdict(list)
    for p in sorted(img_dir.glob("*.png")):
        # var_006_quadcopter_img1.png  ->  key = var_006_quadcopter
        parts = p.stem.rsplit("_img", 1)
        key = parts[0]
        seqs[key].append(p)
    return {k: sorted(v, key=lambda x: int(x.stem.rsplit("_img", 1)[1]))
            for k, v in seqs.items()}


def yolo_detect(model, frame):
    """YOLO ile frame'de tespit yap, bbox listesi döndür (x,y,w,h)."""
    results = model(frame, imgsz=IMGSZ, conf=CONF_THRESH, verbose=False)[0]
    boxes = []
    for box in results.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = map(int, box)
        boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def draw_box(frame, bbox, track_id, color, label="drone"):
    x, y, w, h = [int(v) for v in bbox]
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    text = f"ID:{track_id} {label}"
    cv2.putText(frame, text, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def process_sequence(model, frames: list, seq_name: str):
    """Tek bir görüntü dizisini işle, annotated frame'leri kaydet."""
    trackers = []    # [(cv2.Tracker, track_id)]
    next_id = 0
    out_frames = []

    for f_idx, img_path in enumerate(frames):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        vis = frame.copy()

        H, W = frame.shape[:2]

        def clamp_bbox(bbox):
            x, y, w, h = bbox
            x = max(0, min(x, W - 1))
            y = max(0, min(y, H - 1))
            w = max(1, min(w, W - x))
            h = max(1, min(h, H - y))
            return (x, y, w, h)

        # Her DETECT_EVERY frame'de veya ilk frame'de YOLO çalıştır
        if f_idx % DETECT_EVERY == 0:
            boxes = yolo_detect(model, frame)
            trackers = []
            for bbox in boxes:
                bbox = clamp_bbox(bbox)
                try:
                    t = cv2.TrackerMIL_create()
                    t.init(frame, bbox)
                    trackers.append((t, next_id))
                    next_id += 1
                except cv2.error:
                    pass  # Geçersiz bbox, atla

        # Tracker'ları güncelle ve çiz
        updated = []
        for t, tid in trackers:
            ok, bbox = t.update(frame)
            color = COLORS[tid % len(COLORS)]
            if ok:
                draw_box(vis, bbox, tid, color)
                updated.append((t, tid))
            else:
                # Tracker kayboldu, kırmızı uyarı
                cv2.putText(vis, f"ID:{tid} lost", (10, 30 + tid * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        trackers = updated

        # Frame bilgisi
        cv2.putText(vis, f"{seq_name} | frame {f_idx+1}/{len(frames)}", (8, vis.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        out_path = OUTPUT_DIR / f"{seq_name}_f{f_idx+1:02d}.jpg"
        cv2.imwrite(str(out_path), vis)
        out_frames.append(vis)

    return out_frames


def make_summary_grid(frames, max_cols=5):
    """Tüm frame'leri ızgara şeklinde birleştir."""
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    cols = min(len(frames), max_cols)
    rows = (len(frames) + cols - 1) // cols
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, cols)
        grid[r*h:(r+1)*h, c*w:(c+1)*w] = cv2.resize(f, (w, h))
    return grid


def main():
    model = YOLO(str(MODEL_PATH))
    sequences = group_sequences(IMG_DIR)

    print(f"Toplam sekans: {len(sequences)}")
    print(f"Çıktı klasörü: {OUTPUT_DIR}\n")

    total_detected = 0
    all_sample_frames = []

    for seq_name, frames in sequences.items():
        print(f"  [{seq_name}]  {len(frames)} frame...", end=" ")
        out_frames = process_sequence(model, frames, seq_name)
        if out_frames:
            all_sample_frames.append(out_frames[0])  # her sekansın ilk frame'i özet için
            # Kaç tracker oluşturuldu (naif tahmin: ilk frame'deki YOLO sayısı)
            first = cv2.imread(str(frames[0]))
            n = len(yolo_detect(model, first))
            total_detected += n
            print(f"{n} drone tespit")
        else:
            print("atlandı")

    # Özet grid görüntüsü
    grid = make_summary_grid(all_sample_frames, max_cols=5)
    if grid is not None:
        grid_path = OUTPUT_DIR / "summary_grid.jpg"
        cv2.imwrite(str(grid_path), grid)
        print(f"\nÖzet grid kaydedildi: {grid_path}")

    print(f"\nToplam tespit edilen drone: {total_detected}")
    print(f"Annotated frame'ler: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
