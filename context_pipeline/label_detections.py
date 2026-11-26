
import argparse
import csv
import os
import xml.etree.ElementTree as ET
from collections import defaultdict


def normalize_name(name):
    return " ".join(name.strip().lower().split())


def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)

    area_a = max(0.0, box_a[2] - box_a[0]) * max(
        0.0, box_a[3] - box_a[1]
    )
    area_b = max(0.0, box_b[2] - box_b[0]) * max(
        0.0, box_b[3] - box_b[1]
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def load_ground_truth(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    objects = []

    for obj in root.findall("object"):
        name = normalize_name(obj.findtext("name") or "")
        box = obj.find("bndbox")

        if not name or box is None:
            continue

        # MMDetection's VOC-style loading uses zero-based coordinates.
        # Convert the VOC XML coordinates to the same convention.
        x1 = float(box.findtext("xmin")) - 1.0
        y1 = float(box.findtext("ymin")) - 1.0
        x2 = float(box.findtext("xmax")) - 1.0
        y2 = float(box.findtext("ymax")) - 1.0

        objects.append({
            "class_name": name,
            "bbox": [x1, y1, x2, y2],
            "matched": False
        })

    return objects


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--features", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)

    args = parser.parse_args()

    with open(args.features, "r") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        detections = list(reader)

    if not fieldnames:
        raise ValueError("The feature CSV is empty.")

    required = [
        "image_index", "image_path", "class_name", "score",
        "x1", "y1", "x2", "y2"
    ]

    missing = [field for field in required if field not in fieldnames]

    if missing:
        raise ValueError("Missing CSV columns: {}".format(missing))

    # Group predictions by image, preserving their original CSV order.
    by_image = defaultdict(list)

    for row in detections:
        by_image[row["image_index"]].append(row)

    total_tp = 0
    total_fp = 0
    class_stats = defaultdict(lambda: {"TP": 0, "FP": 0})

    for image_index, image_rows in by_image.items():

        # All rows for an image must refer to the same image file.
        image_names = {
            os.path.splitext(os.path.basename(row["image_path"]))[0]
            for row in image_rows
        }

        if len(image_names) != 1:
            raise ValueError(
                "Image index {} refers to multiple images: {}".format(
                    image_index, image_names
                )
            )

        image_id = image_names.pop()
        xml_path = os.path.join(
            args.annotations, image_id + ".xml"
        )

        if not os.path.isfile(xml_path):
            raise FileNotFoundError(
                "Annotation not found: {}".format(xml_path)
            )

        ground_truth = load_ground_truth(xml_path)

        # matching higher-confidence predictions first.
        sorted_rows = sorted(
            image_rows,
            key=lambda row: float(row["score"]),
            reverse=True
        )

        for row in sorted_rows:
            pred_class = normalize_name(row["class_name"])

            pred_box = [
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"])
            ]

            best_iou = 0.0
            best_gt = None

            for gt in ground_truth:
                if gt["matched"]:
                    continue

                if gt["class_name"] != pred_class:
                    continue

                iou = calculate_iou(pred_box, gt["bbox"])

                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt

            if (
                best_gt is not None
                and best_iou >= args.iou_threshold
            ):
                row["label"] = 1
                best_gt["matched"] = True
                total_tp += 1
                class_stats[pred_class]["TP"] += 1
            else:
                row["label"] = 0
                total_fp += 1
                class_stats[pred_class]["FP"] += 1

            row["best_iou"] = round(best_iou, 6)

    output_dir = os.path.dirname(os.path.abspath(args.output))
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_fields = list(fieldnames)

    for extra in ["best_iou", "label"]:
        if extra not in output_fields:
            output_fields.append(extra)

    with open(args.output, "w") as f:
        writer = csv.DictWriter(f, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(detections)

    
    print("True positives:", total_tp)
    print("False positives:", total_fp)

    if total_tp + total_fp > 0:
        precision = total_tp / float(total_tp + total_fp)
        print("Precision at CSV score cutoff: {:.4f}".format(precision))

    print("\nPer-class results:")

    for class_name, stats in sorted(class_stats.items()):
        print(
            "{}: TP={}, FP={}".format(
                class_name, stats["TP"], stats["FP"]
            )
        )

    print("\nSaved to:", args.output)


if __name__ == "__main__":
    main()
