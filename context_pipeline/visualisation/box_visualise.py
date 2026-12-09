
import argparse
import csv
import os

import cv2
import numpy as np


def find_image(image_path, split):
    """Find the satellite image using its CSV path or image ID."""
    root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )

    image_name = os.path.basename(image_path)

    candidates = [
        image_path,
        os.path.join(root, image_path),
        os.path.join(root, "tools", image_path),
        os.path.join(
            root, "data", "garbage_dump_2022", "VOC2012",
            split, "JPEGImages", image_name
        )
    ]

    for path in candidates:
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        "Could not locate image: {}".format(image_path)
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        default="../context_pipeline/train_features.csv"
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "test"]
    )
    parser.add_argument(
    "--output",
    default=os.path.join(
        os.path.dirname(__file__),
        "..",
        "outputs",
        "box_visualization.png"
    )
    )   
    parser.add_argument(
        "--expansion",
        type=float,
        default=0.25
    )

    args = parser.parse_args()

    with open(args.csv, "r") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("No detections in CSV")

    # Pick a high-confidence detection with a visible box.
    rows.sort(key=lambda r: float(r["score"]), reverse=True)

    selected = None

    for row in rows:
        x1 = float(row["x1"])
        y1 = float(row["y1"])
        x2 = float(row["x2"])
        y2 = float(row["y2"])

        if (x2 - x1) >= 30 and (y2 - y1) >= 30:
            selected = row
            break

    if selected is None:
        raise ValueError("No suitable detection found")

    image_path = find_image(selected["image_path"], args.split)
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Could not read image: " + image_path)

    height, width = image.shape[:2]

    # Original BCA-Net predicted bounding box
    x1 = max(0, min(width - 1, int(round(float(selected["x1"])))))
    y1 = max(0, min(height - 1, int(round(float(selected["y1"])))))
    x2 = max(x1 + 1, min(width, int(round(float(selected["x2"])))))
    y2 = max(y1 + 1, min(height, int(round(float(selected["y2"])))))

    box_width = x2 - x1
    box_height = y2 - y1

    # Expand the box by 25% of its dimensions on each side.
    pad_x = int(round(box_width * args.expansion))
    pad_y = int(round(box_height * args.expansion))

    ex1 = max(0, x1 - pad_x)
    ey1 = max(0, y1 - pad_y)
    ex2 = min(width, x2 + pad_x)
    ey2 = min(height, y2 + pad_y)

    # Construct the context ring.
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[ey1:ey2, ex1:ex2] = 1
    mask[y1:y2, x1:x2] = 0

    # Shade only the ring with transparent blue.
    blue_overlay = np.zeros_like(image)
    blue_overlay[:] = (180, 80, 30)  # BGR

    blended = cv2.addWeighted(
        image, 0.65, blue_overlay, 0.35, 0
    )

    image[mask == 1] = blended[mask == 1]

    red = (0, 0, 139)
    blue = (180, 90, 40)

    cv2.rectangle(image, (ex1, ey1), (ex2 - 1, ey2 - 1), blue, 3)
    cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), red, 3)

    # Add a legend on the satellite image.
    cv2.rectangle(image, (10, 10), (430, 98), (0, 0, 0), -1)

    cv2.putText(
        image, "Red: Original BCA-Net box",
        (20, 38), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, red, 2
    )

    cv2.putText(
        image, "Blue: Extended box",
        (20, 73), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, blue, 2
    )

    output_dir = os.path.dirname(os.path.abspath(args.output))
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    if not cv2.imwrite(args.output, image):
        raise IOError("Could not save output image")

    print("Image:", image_path)
    print("Class:", selected["class_name"])
    print("Confidence:", selected["score"])
    print("Green fraction:", selected["green_fraction"])
    print("Edge density:", selected["edge_density"])
    print("Original box:", (x1, y1, x2, y2))
    print("Extended box:", (ex1, ey1, ex2, ey2))
    print("Visualization saved:", args.output)


if __name__ == "__main__":
    main()
