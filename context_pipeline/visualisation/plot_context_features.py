import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG_COLOR = "#e3dfd7"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

CSV_PATH = os.path.join(PIPELINE_DIR, "train_labeled.csv")
OUTPUT_DIR = os.path.join(PIPELINE_DIR, "outputs")

if not os.path.isdir(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

CLASS_NAMES = [
    "domestic garbage",
    "construction waste",
    "disposed garbage",
    "agriculture forestry"
]

CLASS_LABELS = [
    "Domestic",
    "Construction",
    "Covered",
    "Agriculture"
]

TP_COLOR = "#3f432c"  # green
FP_COLOR = "#efbdbd"  # pink

with open(CSV_PATH, "r") as f:
    rows = list(csv.DictReader(f))

print("Loaded {} detections".format(len(rows)))


def plot_feature(feature, title, filename):
    tp_means = []
    fp_means = []
    tp_counts = []
    fp_counts = []

    for class_name in CLASS_NAMES:
        tp_values = [
            float(row[feature])
            for row in rows
            if row["class_name"] == class_name
            and row["label"] == "1"
            and np.isfinite(float(row[feature]))
        ]

        fp_values = [
            float(row[feature])
            for row in rows
            if row["class_name"] == class_name
            and row["label"] == "0"
            and np.isfinite(float(row[feature]))
        ]

        tp_means.append(np.mean(tp_values) if tp_values else np.nan)
        fp_means.append(np.mean(fp_values) if fp_values else np.nan)
        tp_counts.append(len(tp_values))
        fp_counts.append(len(fp_values))

    x = np.arange(len(CLASS_NAMES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    bars_tp = ax.bar(
        x - width / 2,
        tp_means,
        width,
        label="True positive",
        color=TP_COLOR
    )

    bars_fp = ax.bar(
        x + width / 2,
        fp_means,
        width,
        label="False positive",
        color=FP_COLOR
    )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_LABELS)
    ax.set_ylabel("Average fraction")
    ax.set_title(title, fontsize=15, pad=15)
    ax.set_ylim(0, 0.30)
    ax.set_yticks(np.arange(0, 0.301, 0.05))

    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)

    for bars, counts in [
        (bars_tp, tp_counts),
        (bars_fp, fp_counts)
    ]:
        for bar, count in zip(bars, counts):
            if count > 0 and np.isfinite(bar.get_height()):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + ax.get_ylim()[1] * 0.015,
                    "n={}".format(count),
                    ha="center",
                    va="bottom",
                    fontsize=9
                )

    plt.tight_layout()

    output = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(
        output,
        dpi=250,
        bbox_inches="tight",
        facecolor=fig.get_facecolor()
    )
    plt.close()

    print("Saved:", output)


plot_feature(
    "green_fraction",
    "Average green fraction by waste class",
    "green_fraction_by_class.png"
)

plot_feature(
    "edge_density",
    "Average edge density by waste class",
    "edge_density_by_class.png"
)