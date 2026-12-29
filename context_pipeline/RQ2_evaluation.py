
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve


# ==========================================
# 1. Load data
# ==========================================

BASE = os.path.dirname(os.path.abspath(__file__))

train = pd.read_csv(os.path.join(BASE, "train_labeled.csv"))
test = pd.read_csv(os.path.join(BASE, "test_labeled.csv"))

OUTPUT_DIR = os.path.join(BASE, "outputs")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

os.makedirs(PLOT_DIR, exist_ok=True)

classes = {
    0: "Domestic",
    1: "Construction",
    2: "Covered",
    3: "Agriculture"
}

experiments = {
    "RF original context": [
        "score",
        "green_fraction",
        "edge_density"
    ],
    "RF extended context": [
        "score",
        "green_fraction",
        "edge_density",
        "texture_std",
        "edge_orientation_coherence"
    ]
}

colors = {
    "BCA-Net only": "#1c375f",
    "RF original context": "#79838a",
    "RF extended context": "#b48c8b"
}


# ==========================================
# 2. Train Random Forest models
# ==========================================

scores = {
    "BCA-Net only": test["score"].values
}

for name, features in experiments.items():

    print("Training:", name)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=4
    )

    rf.fit(train[features], train["label"])

    scores[name] = rf.predict_proba(
        test[features]
    )[:, 1]


# ==========================================
# 3. Evaluation functions
# ==========================================

def evaluate(class_name, method, labels, selected, threshold):

    tp = int(np.sum((labels == 1) & selected))
    fp = int(np.sum((labels == 0) & selected))

    total_tp_candidates = int(np.sum(labels == 1))

    precision = tp / float(tp + fp) if tp + fp else 0

    retention = (
        tp / float(total_tp_candidates)
        if total_tp_candidates else 0
    )

    f1 = (
        2 * precision * retention / (precision + retention)
        if precision + retention else 0
    )

    return {
        "Class": class_name,
        "Method": method,
        "Threshold": round(float(threshold), 4),
        "TP kept": tp,
        "FP kept": fp,
        "Precision (%)": round(100 * precision, 2),
        "TP retention (%)": round(100 * retention, 2),
        "Candidate F1 (%)": round(100 * f1, 2)
    }


def matched_bca_threshold(labels, bca_scores, target_tp):

    best_threshold = None
    best_fp = None
    best_tp = None

    for threshold in np.unique(bca_scores):

        selected = bca_scores >= threshold

        tp = int(np.sum((labels == 1) & selected))
        fp = int(np.sum((labels == 0) & selected))

        if tp >= target_tp:

            if (
                best_fp is None
                or fp < best_fp
                or (fp == best_fp and tp < best_tp)
            ):
                best_threshold = threshold
                best_fp = fp
                best_tp = tp

    return best_threshold


# ==========================================
# 4. Set up three plots
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 4.5),
    sharex=True,
    sharey=True
)

# Plot indices for the three displayed categories
plot_indices = {
    0: 0,  # Domestic
    1: 1,  # Construction
    3: 2   # Agriculture
}

results = []


# ==========================================
# 5. Evaluate every waste category
# ==========================================

for class_id, class_name in classes.items():

    mask = test["class_id"].values == class_id
    labels = test.loc[mask, "label"].values

    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))

    print("\nClass:", class_name)
    print("TP candidates:", positives)
    print("FP candidates:", negatives)

    class_scores = {
        name: values[mask]
        for name, values in scores.items()
    }

    bca_scores = class_scores["BCA-Net only"]

    # BCA-Net fixed confidence thresholds
    for threshold in [0.01, 0.50]:

        selected = bca_scores >= threshold

        results.append(
            evaluate(
                class_name,
                "BCA-Net >= {:.2f}".format(threshold),
                labels,
                selected,
                threshold
            )
        )

    # RF results and matched BCA-Net comparisons
    for name in experiments:

        rf_scores = class_scores[name]
        rf_threshold = 0.50

        rf_selected = rf_scores >= rf_threshold

        rf_result = evaluate(
            class_name,
            name,
            labels,
            rf_selected,
            rf_threshold
        )

        results.append(rf_result)

        matched_threshold = matched_bca_threshold(
            labels,
            bca_scores,
            rf_result["TP kept"]
        )

        if matched_threshold is not None:

            selected_bca = bca_scores >= matched_threshold

            results.append(
                evaluate(
                    class_name,
                    "BCA matched to " + name,
                    labels,
                    selected_bca,
                    matched_threshold
                )
            )

    # Covered waste stays in CSV but is not plotted
    if class_id == 2:
        continue

    # ======================================
    # 6. Precision-recall plot for this class
    # ======================================

    ax = axes[plot_indices[class_id]]

    for name, values in class_scores.items():

        precision, recall, _ = precision_recall_curve(
            labels, values
        )

        ax.plot(
            recall,
            precision,
            label=name,
            color=colors[name],
            linewidth=1.6
        )

    ax.set_title(
        "{} waste ({} TP candidates)".format(
            class_name, positives
        ),
        fontsize=11,
        fontweight="normal"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.set_xlabel(
        "TP candidate retention",
        fontsize=10
    )

    ax.grid(
        alpha=0.15,
        linestyle="--"
    )

axes[0].set_ylabel(
    "Precision",
    fontsize=10
)


# ==========================================
# 7. Figure title and legend
# ==========================================

handles, legend_labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    legend_labels,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.01),
    ncol=3,
    frameon=False,
    fontsize=10
)

fig.suptitle(
    "Precision-Recall Performance by Waste Category",
    fontsize=14,
    fontweight="normal"
)

plt.tight_layout(rect=[0, 0.12, 1, 0.93])


# ==========================================
# 8. Save plot
# ==========================================

plot_path = os.path.join(
    PLOT_DIR,
    "RQ2_per_class_precision_recall.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSaved plot:", plot_path)


# ==========================================
# 9. Save results table
# ==========================================

results_df = pd.DataFrame(results)

print("\nRQ2 RESULTS")
print("-" * 90)
print(results_df.to_string(index=False))

csv_path = os.path.join(
    OUTPUT_DIR,
    "RQ2_per_class.csv"
)

results_df.to_csv(csv_path, index=False)

print("\nSaved results:", csv_path)
