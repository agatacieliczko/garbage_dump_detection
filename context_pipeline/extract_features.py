
import argparse
import csv
from pathlib import Path
import cv2
import mmcv
import numpy as np
from mmcv import Config
from mmdet.datasets import build_dataset


def extract_features(image, bbox, expansion=0.25):

    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(float, bbox)

    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))

    bw = x2 - x1
    bh = y2 - y1

    if bw <= 0 or bh <= 0:
        return np.nan, np.nan, np.nan, np.nan

    # expand bounding box by 25% on each side
    ex1 = max(0, int(np.floor(x1 - expansion * bw)))
    ey1 = max(0, int(np.floor(y1 - expansion * bh)))
    ex2 = min(width, int(np.ceil(x2 + expansion * bw)))
    ey2 = min(height, int(np.ceil(y2 + expansion * bh)))

    region = image[ey1:ey2, ex1:ex2]

    if region.size == 0:
        return np.nan, np.nan, np.nan, np.nan

    # use only pixels outside the original box
    mask = np.ones(region.shape[:2], dtype=bool)

    bx1 = max(0, int(np.floor(x1)) - ex1)
    by1 = max(0, int(np.floor(y1)) - ey1)
    bx2 = min(region.shape[1], int(np.ceil(x2)) - ex1)
    by2 = min(region.shape[0], int(np.ceil(y2)) - ey1)

    mask[by1:by2, bx1:bx2] = False

    if not mask.any():
        return np.nan, np.nan, np.nan, np.nan

    # Green fraction
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 40, 40], dtype=np.uint8)
    upper_green = np.array([85, 255, 255], dtype=np.uint8)

    green_mask = cv2.inRange(
        hsv, lower_green, upper_green
    ) > 0

    green_fraction = float(green_mask[mask].mean())

    # Convert image to grayscale
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

    # Edge density
    edges = cv2.Canny(gray, 100, 200) > 0

    edge_density = float(edges[mask].mean())

    # Texture variation
    texture_std = float(gray[mask].std())

    # FEATURE 4: Edge orientation coherence
    # Calculate horizontal and vertical brightness gradients
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    # Calculate gradient orientation in radians
    angles = np.arctan2(gy, gx)

    # Consider only edge pixels outside the original box
    valid_edges = edges & mask & ((gx * gx + gy * gy) > 1e-6)

    if valid_edges.any():
        edge_angles = angles[valid_edges]

        mean_cos = np.cos(2 * edge_angles).mean()
        mean_sin = np.sin(2 * edge_angles).mean()

        edge_orientation_coherence = float(
            np.sqrt(mean_cos ** 2 + mean_sin ** 2)
        )
    else:
        edge_orientation_coherence = 0.0

    return (
        green_fraction,
        edge_density,
        texture_std,
        edge_orientation_coherence
    )


def get_image_path(dataset, index):
    info = dataset.data_infos[index]
    filename = info["filename"]

    path = Path(filename)

    if not path.is_absolute():
        path = Path(dataset.img_prefix) / path

    return path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expansion", type=float, default=0.25)
    parser.add_argument("--min-score", type=float, default=0.01)

    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.data.test.test_mode = True

    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    results = mmcv.load(args.predictions)

    if len(results) != len(dataset):
        raise ValueError(
            "Predictions: {}, dataset images: {}".format(
                len(results), len(dataset)
            )
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "image_index", "image_path",
        "class_id", "class_name",
        "score", "x1", "y1", "x2", "y2",
        "green_fraction", "edge_density",
        "texture_std", "edge_orientation_coherence"
    ]

    rows_written = 0

    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for image_index, result in enumerate(results):
            image_path = get_image_path(dataset, image_index)

            image = cv2.imread(str(image_path))

            if image is None:
                raise FileNotFoundError(
                    "Cannot read image: {}".format(image_path)
                )

            if isinstance(result, tuple):
                result = result[0]

            if len(result) != len(dataset.CLASSES):
                raise ValueError(
                    "Unexpected number of classes for image {}".format(
                        image_index
                    )
                )

            for class_id, detections in enumerate(result):
                detections = np.asarray(
                    detections, dtype=np.float32
                ).reshape(-1, 5)

                for detection in detections:
                    x1, y1, x2, y2, score = map(
                        float, detection
                    )

                    if score < args.min_score:
                        continue

                    green, edge, texture, orientation = extract_features(
                        image,
                        [x1, y1, x2, y2],
                        args.expansion
                    )

                    writer.writerow({
                        "image_index": image_index,
                        "image_path": str(image_path),
                        "class_id": class_id,
                        "class_name": dataset.CLASSES[class_id],
                        "score": score,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "green_fraction": green,
                        "edge_density": edge,
                        "texture_std": texture,
                        "edge_orientation_coherence": orientation
                    })

                    rows_written += 1

            if (image_index + 1) % 100 == 0:
                print(
                    "Processed {}/{} images".format(
                        image_index + 1, len(dataset)
                    )
                )

    print("Images:", len(dataset))
    print("Detections saved:", rows_written)


if __name__ == "__main__":
    main()
