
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

# Total ground-truth dumpsites in the test dataset
TOTAL_GT = 906

# Our two contextual-feature experiments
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


# ==========================================
# 2. Evaluation function
# ==========================================

def evaluate(name, selected):

    kept = test.loc[selected]

    tp = int((kept["label"] == 1).sum())
    fp = int((kept["label"] == 0).sum())

    precision = tp / float(tp + fp) if tp + fp else 0
    recall = tp / float(TOTAL_GT)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "Method": name,
        "TP": tp,
        "FP": fp,
        "Precision (%)": round(100 * precision, 2),
        "Recall (%)": round(100 * recall, 2),
        "F1 (%)": round(100 * f1, 2)
    }


# ==========================================
# 3. BCA-Net confidence-only baseline
# ==========================================

results = []

results.append(
    evaluate(
        "BCA-Net (score >= 0.01)",
        test["score"] >= 0.01
    )
)

results.append(
    evaluate(
        "BCA-Net (score >= 0.50)",
        test["score"] >= 0.50
    )
)

# Scores used for precision-recall curves
curve_scores = {
    "BCA-Net only": test["score"].values
}


# ==========================================
# 4. Train and evaluate Random Forests
# ==========================================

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

    rf.fit(
        train[features],
        train["label"]
    )

    probabilities = rf.predict_proba(
        test[features]
    )[:, 1]

    # Fixed RF probability threshold
    predictions = probabilities >= 0.5

    # Store scores for precision-recall curve
    curve_scores[name] = probabilities

    # Evaluate RF
    rf_result = evaluate(name, predictions)
    results.append(rf_result)

    # ======================================
    # 5. BCA-Net at matched recall
    # ======================================

    rf_tp = rf_result["TP"]

    # Find confidence threshold giving at least
    # as many correct detections as this RF
    best_threshold = None
    best_fp = None

    for threshold in sorted(test["score"].unique()):

        selected = test["score"] >= threshold

        tp = int((test.loc[selected, "label"] == 1).sum())
        fp = int((test.loc[selected, "label"] == 0).sum())

        if tp >= rf_tp:

            if best_fp is None or fp < best_fp:
                best_threshold = threshold
                best_fp = fp

    if best_threshold is not None:

        results.append(
            evaluate(
                "BCA matched to " + name,
                test["score"] >= best_threshold
            )
        )

        print(
            "Matched BCA threshold: {:.4f}".format(
                best_threshold
            )
        )


# ==========================================
# 6. Print and save results table
# ==========================================

results_df = pd.DataFrame(results)

print("\nRQ1 RESULTS")
print("-" * 75)
print(results_df.to_string(index=False))

csv_path = os.path.join(
    OUTPUT_DIR,
    "RQ1.csv"
)

results_df.to_csv(csv_path, index=False)

print("\nSaved table:", csv_path)


# ==========================================
# 7. Precision-recall curves
# ==========================================

colors = {
    "BCA-Net only": "#9c9b95",
    "RF original context": "#64714d",
    "RF extended context": "#b87757"
}

fig, ax = plt.subplots(figsize=(9, 6))

for name, scores in curve_scores.items():

    precision, candidate_recall, thresholds = (
        precision_recall_curve(
            test["label"].values,
            scores
        )
    )

    # Convert candidate-level recall to
    # approximate full detector recall
    detection_recall = (
        candidate_recall
        * test["label"].sum()
        / float(TOTAL_GT)
    )

    # Plot each model across all thresholds
    ax.plot(
        detection_recall,
        precision,
        label=name,
        color=colors[name]
    )


# ==========================================
# 8. Style and save plot
# ==========================================

ax.set_xlabel(
    "Detection recall",
    fontsize=12
)
ax.set_ylabel(
    "Precision",
    fontsize=12
)
ax.set_title(
    "Effect of visual context on BCA-Net detections",
    fontsize=14,
)
ax.set_xlim(0, 0.9)
ax.set_ylim(0, 1.0)

ax.grid(alpha=0.15, linestyle="--")
ax.legend(frameon=False, loc="best")

plt.tight_layout()

plot_path = os.path.join(
    PLOT_DIR,
    "RQ1_precision_recall.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)
plt.close()
print("Saved plot:", plot_path)
