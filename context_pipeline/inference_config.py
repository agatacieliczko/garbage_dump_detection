
import argparse
import os

from mmcv import Config
from mmdet.datasets import build_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a BCA-Net inference config for training images."
    )

    parser.add_argument(
        "--config",
        default="../_myconfigs/pascal_voc/"
        "faster_rcnn_r50_fpn_1x_voc0712_all_layer_SE_with_"
        "ClassBalancedDataset_and_low_nms_score_config_and_data_augumentation.py",
        help="Original BCA-Net configuration"
    )

    parser.add_argument(
        "--data-dir",
        default="../data/garbage_dump_2022/VOC2012/train",
        help="Directory containing train.txt, JPEGImages and Annotations"
    )

    parser.add_argument(
        "--output",
        default="../context_pipeline/train_inference_config.py",
        help="Path to save the generated inference configuration"
    )

    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    train_list = os.path.join(data_dir, "train.txt")

    if not os.path.isfile(train_list):
        raise FileNotFoundError(
            "Training image list not found: {}".format(train_list)
        )

    cfg = Config.fromfile(args.config)

    # reusing the TEST pipeline for inference, with the training images instead
    cfg.data.test.ann_file = train_list
    cfg.data.test.img_prefix = data_dir

    cfg.data.test.test_mode = True

    # Check that MMDetection can load the images correctly.
    dataset = build_dataset(cfg.data.test)

    with open(train_list, "r") as f:
        image_ids = [
            line.strip()
            for line in f
            if line.strip()
        ]

    print("Images listed in train.txt:", len(image_ids))
    print("Images loaded by MMDetection:", len(dataset))

    if len(dataset) != len(image_ids):
        raise ValueError(
            "Dataset mismatch: {} IDs but {} loaded images".format(
                len(image_ids), len(dataset)
            )
        )

    # Save the new config without modifying the original.
    output_path = os.path.abspath(args.output)
    output_dir = os.path.dirname(output_path)

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    cfg.dump(output_path)


    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
