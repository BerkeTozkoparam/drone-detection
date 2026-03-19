"""
Drone Detection - Model Test Script
best.pt modelini Airport_Drone_Dataset üzerinde test eder.
"""

from ultralytics import YOLO
from pathlib import Path
import yaml

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best.pt"
DATASET_DIR = BASE_DIR / "Airport_Drone_Dataset"
DATA_YAML = DATASET_DIR / "data.yaml"

# data.yaml içindeki path'i mutlak yap
with open(DATA_YAML) as f:
    data_cfg = yaml.safe_load(f)

data_cfg["path"] = str(DATASET_DIR)
data_cfg["val"] = "images"

tmp_yaml = BASE_DIR / "data_test_tmp.yaml"
with open(tmp_yaml, "w") as f:
    yaml.dump(data_cfg, f)

print(f"Model  : {MODEL_PATH}")
print(f"Dataset: {DATASET_DIR}")
print(f"Toplam görüntü: {len(list((DATASET_DIR / 'images').glob('*.png')))}")
print("-" * 50)

model = YOLO(str(MODEL_PATH))

results = model.val(
    data=str(tmp_yaml),
    imgsz=640,
    conf=0.25,
    iou=0.5,
    verbose=True,
    save_json=False,
)

print("\n" + "=" * 50)
print("TEST SONUÇLARI")
print("=" * 50)
print(f"mAP@0.5      : {results.box.map50:.4f}")
print(f"mAP@0.5:0.95 : {results.box.map:.4f}")
print(f"Precision    : {results.box.mp:.4f}")
print(f"Recall       : {results.box.mr:.4f}")

# Sınıf bazlı sonuçlar
print("\nSınıf Bazlı:")
for i, cls_name in enumerate(results.names.values()):
    ap50 = results.box.ap50[i] if i < len(results.box.ap50) else float("nan")
    print(f"  {cls_name}: AP@0.5 = {ap50:.4f}")

tmp_yaml.unlink(missing_ok=True)
