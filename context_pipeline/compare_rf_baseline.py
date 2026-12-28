import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_score, recall_score, f1_score

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "train_labeled.csv"))

features = [
    "score",
    "class_id",
    "green_fraction",
    "edge_density",
    "texture_std",
    "edge_orientation_coherence"
]

# Use the same validation split as before
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(df, groups=df["image_index"])
)

train = df.iloc[train_idx]
val = df.iloc[val_idx]

# Train Random Forest
rf = RandomForestClassifier(
    class_weight="balanced",
    max_depth=20,
    min_samples_leaf=2,
    min_samples_split=5,
    n_estimators=200,
    random_state=42
)

rf.fit(train[features], train["label"])

# RF probabilities
rf_probabilities = rf.predict_proba(val[features])[:, 1]

# Original BCA-Net confidence scores
bca_scores = val["score"].values
y_true = val["label"].values

# Calculate precision and recall
def evaluate(predictions):
    return (
        precision_score(y_true, predictions, zero_division=0),
        recall_score(y_true, predictions, zero_division=0),
        f1_score(y_true, predictions, zero_division=0)
    )

# Try several RF thresholds
for rf_threshold in [0.3, 0.4, 0.5, 0.6]:

    rf_predictions = (
        rf_probabilities >= rf_threshold
    ).astype(int)

    rf_precision, rf_recall, rf_f1 = evaluate(
        rf_predictions
    )

    # Find confidence-only threshold with at least
    # the same recall, maximizing precision
    best_baseline = None

    for threshold in np.unique(bca_scores):

        baseline_predictions = (
            bca_scores >= threshold
        ).astype(int)

        precision, recall, f1 = evaluate(
            baseline_predictions
        )

        if recall >= rf_recall - 1e-10:
            if (
                best_baseline is None
                or precision > best_baseline[1]
            ):
                best_baseline = (
                    threshold, precision, recall, f1
                )

    print("\nRF threshold: {:.2f}".format(rf_threshold))

    print(
        "Random Forest:    Precision={:.3f}, Recall={:.3f}, F1={:.3f}".format(
            rf_precision, rf_recall, rf_f1
        )
    )

    print(
        "BCA-Net only:     Precision={:.3f}, Recall={:.3f}, F1={:.3f}, Score threshold={:.3f}".format(
            best_baseline[1],
            best_baseline[2],
            best_baseline[3],
            best_baseline[0]
        )
    )
