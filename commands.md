# Context-Aware Dumpsite Detection: Training Pipeline Commands

## 1. Start the Podman container (host terminal)

```bash
podman start bca-net-new
podman exec -it bca-net-new /bin/bash
```

## 2. Change to the tools directory (inside container)

```bash
cd /garbage_dump_detection/tools
```

## 3. Prepare the configuration for inference on training images

```bash
python ../context_pipeline/prepare_inference_config.py
```

**Output:** `context_pipeline/train_inference_config.py`

## 4. Run BCA-Net inference on training images

This uses the original `test.py` and the existing checkpoint to predict bounding boxes, classes, and confidence scores.

```bash
python test.py \
  ../context_pipeline/train_inference_config.py \
  ../checkpoint_backup/epoch_48.pth \
  --out ../context_pipeline/bcanet_train_results.pkl
```

**Output:** `context_pipeline/bcanet_train_results.pkl`  

## 5. Extract contextual features with OpenCV

```bash
python ../context_pipeline/extract_features.py \
  --config ../context_pipeline/train_inference_config.py \
  --predictions ../context_pipeline/bcanet_train_results.pkl \
  --output ../context_pipeline/train_features.csv \
  --expansion 0.25 \
  --min-score 0.01
```

**Output:** `context_pipeline/train_features.csv`

## 6. Label the predictions against ground-truth annotations

```bash
python ../context_pipeline/label_detections.py \
  --features ../context_pipeline/train_features.csv \
  --annotations ../data/garbage_dump_2022/VOC2012/train/Annotations \
  --output ../context_pipeline/train_labeled.csv \
  --iou-threshold 0.5
```

**Output:** `context_pipeline/train_labeled.csv`

## 7. Check the CSV

Count labels and images with detections:

```bash
python - <<'PY'
import csv
from collections import Counter

with open('../context_pipeline/train_labeled.csv') as f:
    rows = list(csv.DictReader(f))

print('Total detections:', len(rows))
print('Labels:', Counter(row['label'] for row in rows))
print('Images with detections:', len(set(row['image_index'] for row in rows)))
PY
```
