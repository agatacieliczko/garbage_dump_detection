# Context-Aware Dumpsite Detection: Pipeline Commands

## 1. Start the Podman container

Run in the **host terminal**:

```bash
podman start bca-net-new
podman exec -it bca-net-new /bin/bash
```

All remaining commands are executed **inside the container**.

```bash
cd /garbage_dump_detection/tools
```

---

# PART A — TRAINING DATA

**Purpose:** Generate predictions and labels from the training images, which will later be used to train and validate our Random Forest.

## 2. Prepare the training inference configuration

```bash
python ../context_pipeline/prepare_inference_config.py
```

**Output:** `context_pipeline/train_inference_config.py`

This modifies the original BCA-Net configuration to process training images instead of test images.

## 3. Run BCA-Net inference on TRAIN images

```bash
CUDA_VISIBLE_DEVICES=1 python test.py \
  ../context_pipeline/train_inference_config.py \
  ../checkpoint_backup/epoch_48.pth \
  --out ../context_pipeline/bcanet_train_results.pkl
```

**Output:** `context_pipeline/bcanet_train_results.pkl`

This generates bounding boxes, class predictions and confidence scores for the training images.

## 4. Extract contextual features from TRAIN predictions

```bash
python ../context_pipeline/extract_features.py \
  --config ../context_pipeline/train_inference_config.py \
  --predictions ../context_pipeline/bcanet_train_results.pkl \
  --output ../context_pipeline/train_features.csv \
  --expansion 0.25 \
  --min-score 0.01
```

**Output:** `context_pipeline/train_features.csv`

For each detection with confidence ≥ 0.01, we calculate:
- Green fraction in the surrounding region.
- Canny edge density in the surrounding region.

## 5. Label TRAIN predictions as TP or FP

```bash
python ../context_pipeline/label_detections.py \
  --features ../context_pipeline/train_features.csv \
  --annotations ../data/garbage_dump_2022/VOC2012/train/Annotations \
  --output ../context_pipeline/train_labeled.csv \
  --iou-threshold 0.5
```

**Output:** `context_pipeline/train_labeled.csv`


Labels:
- `1` = True positive
- `0` = False positive

**This is the dataset we use to train and validate the Random Forest.**

## 6. Check TRAIN labels

```bash
python - <<'PY'
import csv
from collections import Counter

with open('../context_pipeline/train_labeled.csv') as f:
    rows = list(csv.DictReader(f))

print('Total TRAIN detections:', len(rows))
print('Labels:', Counter(row['label'] for row in rows))
print('TRAIN images with detections:',
      len(set(row['image_index'] for row in rows)))
PY
```

---

# PART B — TEST DATA

**Purpose:** Generate detections and labels for evaluating the Random Forest on images not used for its training.

## 7. Run BCA-Net inference on TEST images

```bash
CUDA_VISIBLE_DEVICES=1 python test.py \
  ../_myconfigs/pascal_voc/faster_rcnn_r50_fpn_1x_voc0712_all_layer_SE_with_ClassBalancedDataset_and_low_nms_score_config_and_data_augumentation.py \
  ../checkpoint_backup/epoch_48.pth \
  --out ../bcanet_test_results.pkl
```

**Output:** `bcanet_test_results.pkl`


## 8. Extract contextual features from TEST predictions

```bash
python ../context_pipeline/extract_features.py \
  --config ../_myconfigs/pascal_voc/faster_rcnn_r50_fpn_1x_voc0712_all_layer_SE_with_ClassBalancedDataset_and_low_nms_score_config_and_data_augumentation.py \
  --predictions ../bcanet_test_results.pkl \
  --output ../context_pipeline/test_features.csv \
  --expansion 0.25 \
  --min-score 0.01
```

**Output:** `context_pipeline/test_features.csv`


## 9. Label TEST predictions as TP or FP

```bash
python ../context_pipeline/label_detections.py \
  --features ../context_pipeline/test_features.csv \
  --annotations ../data/garbage_dump_2022/VOC2012/test/Annotations \
  --output ../context_pipeline/test_labeled.csv \
  --iou-threshold 0.5
```

**Output:** `context_pipeline/test_labeled.csv`


## 10. Check TEST labels

```bash
python - <<'PY'
import csv
from collections import Counter

with open('../context_pipeline/test_labeled.csv') as f:
    rows = list(csv.DictReader(f))

print('Total TEST detections:', len(rows))
print('Labels:', Counter(row['label'] for row in rows))
print('TEST images with detections:',
      len(set(row['image_index'] for row in rows)))
PY
```

---

# PART C - ORIGINAL BCA-NET EVALUATION

**Purpose:** Measure the performance of the original detector before applying our Random Forest.

## 11. Evaluate original BCA-Net on TEST images

```bash
python ../context_pipeline/BCA_evaluation.py \
  --config ../_myconfigs/pascal_voc/faster_rcnn_r50_fpn_1x_voc0712_all_layer_SE_with_ClassBalancedDataset_and_low_nms_score_config_and_data_augumentation.py \
  --predictions ../bcanet_test_results.pkl \
  --score-threshold 0.5 \
  --iou-threshold 0.5
```

This calculates:
- True positives and false positives.
- Precision, recall and F1 score.
- Results per waste class and overall.


### Optional: Original BCA-Net mAP evaluation

```bash
python test.py \
  ../_myconfigs/pascal_voc/faster_rcnn_r50_fpn_1x_voc0712_all_layer_SE_with_ClassBalancedDataset_and_low_nms_score_config_and_data_augumentation.py \
  ../checkpoint_backup/epoch_48.pth \
  --eval mAP
```

