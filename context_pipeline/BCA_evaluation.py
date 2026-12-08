
import argparse

import mmcv
import numpy as np
from mmcv import Config
from mmdet.datasets import build_dataset


def calculate_iou(box, gt_boxes):
    """IoU between one predicted box and multiple ground-truth boxes."""
    if len(gt_boxes) == 0:
        return np.array([], dtype=np.float32)

    x1 = np.maximum(box[0], gt_boxes[:, 0])
    y1 = np.maximum(box[1], gt_boxes[:, 1])
    x2 = np.minimum(box[2], gt_boxes[:, 2])
    y2 = np.minimum(box[3], gt_boxes[:, 3])

    intersection = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)

    box_area = max(box[2] - box[0], 0) * max(box[3] - box[1], 0)
    gt_areas = (
        np.maximum(gt_boxes[:, 2] - gt_boxes[:, 0], 0)
        * np.maximum(gt_boxes[:, 3] - gt_boxes[:, 1], 0)
    )

    union = box_area + gt_areas - intersection

    return intersection / np.maximum(union, 1e-10)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--iou-threshold", type=float, default=0.5)

    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.data.test.test_mode = True

    dataset = build_dataset(cfg.data.test)
    results = mmcv.load(args.predictions)

    if len(results) != len(dataset):
        raise ValueError(
            "Predictions: {}, dataset images: {}".format(
                len(results), len(dataset)
            )
        )

    class_names = dataset.CLASSES
    num_classes = len(class_names)

    tp = np.zeros(num_classes, dtype=np.int64)
    fp = np.zeros(num_classes, dtype=np.int64)
    gt_counts = np.zeros(num_classes, dtype=np.int64)

    for image_idx in range(len(dataset)):
        annotations = dataset.get_ann_info(image_idx)

        gt_boxes = np.asarray(
            annotations["bboxes"], dtype=np.float32
        ).reshape(-1, 4)

        gt_labels = np.asarray(
            annotations["labels"], dtype=np.int64
        )

        image_results = results[image_idx]

        # Some MMDetection models return (bbox_results, segm_results).
        if isinstance(image_results, tuple):
            image_results = image_results[0]

        for class_id in range(num_classes):
            class_gt = gt_boxes[gt_labels == class_id]
            gt_counts[class_id] += len(class_gt)

            matched = np.zeros(len(class_gt), dtype=bool)

            detections = np.asarray(
                image_results[class_id], dtype=np.float32
            ).reshape(-1, 5)

            detections = detections[
                detections[:, 4] >= args.score_threshold
            ]

            # Highest confidence first.
            order = np.argsort(-detections[:, 4])

            for detection in detections[order]:
                if len(class_gt) == 0:
                    fp[class_id] += 1
                    continue

                ious = calculate_iou(detection[:4], class_gt)
                best_idx = int(np.argmax(ious))

                if (
                    ious[best_idx] >= args.iou_threshold
                    and not matched[best_idx]
                ):
                    tp[class_id] += 1
                    matched[best_idx] = True
                else:
                    fp[class_id] += 1

    print("\nOriginal BCA-Net results")
    print("Score threshold:", args.score_threshold)
    print("IoU threshold:", args.iou_threshold)
    print("-" * 91)

    print("{:<23} {:>5} {:>6} {:>6} {:>11} {:>11} {:>11}".format(
        "Class", "GT", "TP", "FP", "Precision", "Recall", "F1"
    ))

    for i, name in enumerate(class_names):
        p = tp[i] / float(tp[i] + fp[i]) if tp[i] + fp[i] else 0
        r = tp[i] / float(gt_counts[i]) if gt_counts[i] else 0
        f1 = 2 * p * r / (p + r) if p + r else 0

        print("{:<23} {:>5} {:>6} {:>6} {:>10.2%} {:>10.2%} {:>10.2%}".format(
            name, gt_counts[i], tp[i], fp[i], p, r, f1
        ))

    total_tp = int(tp.sum())
    total_fp = int(fp.sum())
    total_gt = int(gt_counts.sum())

    p = total_tp / float(total_tp + total_fp) if total_tp + total_fp else 0
    r = total_tp / float(total_gt) if total_gt else 0
    f1 = 2 * p * r / (p + r) if p + r else 0

    print("-" * 91)
    print("{:<23} {:>5} {:>6} {:>6} {:>10.2%} {:>10.2%} {:>10.2%}".format(
        "OVERALL", total_gt, total_tp, total_fp, p, r, f1
    ))


if __name__ == "__main__":
    main()
