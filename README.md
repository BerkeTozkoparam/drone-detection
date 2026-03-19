# 🛸 Drone Detection & Tracking

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green?style=flat-square&logo=opencv)
![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux-lightgrey?style=flat-square)

**Real-time drone detection and tracking using YOLOv8 + OpenCV TrackerMIL**

</div>

---

## Results

| Metric | Score |
|---|---|
| mAP@0.5 | **0.9025** |
| mAP@0.5:0.95 | 0.3652 |
| Precision | 0.8968 |
| Recall | 0.8214 |

> Evaluated on 111 images · 112 drone instances · Apple M4 CPU

---

## How It Works

```
Video / Image Sequence
        │
        ▼
  ┌─────────────┐     every 5 frames
  │  YOLOv8n   │ ──────────────────────► New detections + IDs
  └─────────────┘
        │
        ▼  in-between frames
  ┌─────────────┐
  │  TrackerMIL │ ──────────────────────► Fast bbox update (~10x)
  └─────────────┘
        │
        ▼
  Annotated Output
```

YOLO runs every N frames for accurate detection, OpenCV handles the frames in between — keeping CPU usage low while maintaining smooth tracking.

---

## Files

| File | Description |
|---|---|
| `training.py` | Colab training script — downloads dataset via KaggleHub, trains YOLOv8n for 20 epochs |
| `test_model.py` | Validates `best.pt` on the Airport Drone Dataset, prints mAP / Precision / Recall |
| `track_drones.py` | Processes image sequences, saves annotated frames per variant |
| `track_video.py` | Full video pipeline with HUD overlay, outputs annotated `.mp4` |
| `best.pt` | Trained model weights |

---

## Quickstart

```bash
pip install ultralytics opencv-python

# Test the model
python test_model.py

# Track on a video
python track_video.py
```

> Change the `VIDEO_PATH` variable in `track_video.py` to point to your file.

---

## Dataset

[Airport Drone Dataset](https://www.kaggle.com/datasets/muki2003/yolo-drone-detection-dataset) — YOLO format, 1 class (`drone`), 111 images across 26 variants (quadcopter & hexacopter).

---

## Training

Model was trained on Google Colab using `yolov8n.pt` as base:
- **10 epochs** initial training
- **10 epochs** fine-tuning from `last.pt`
- Input size: 640×640
