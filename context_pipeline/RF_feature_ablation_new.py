import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_recall_curve, f1_score

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "train_labeled.csv"))

# Features to compare
experiments = {
    "Original context": [
        "score", "green_fraction", "edge_density"
    ],
    "+ Texture": [
        "score", "green_fraction", "edge_density",
        "texture_std"
    ],
    "+ Orientation": [
        "score", "green_fraction", "edge_density",
        "edge_orientation_coherence"
    ],
    "All visual features": [
        "score", "green_fraction", "edge_density",
        "texture_std", "edge_orientation_coherence"
    ],
    "All + class ID": [
        "score", "class_id", "green_fraction",
        "edge_density", "texture_std",
        "edge_orientation_coherence"
    ]
}

# Use the same image-level split as previous experiments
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

y_train = train["label"]
y_val = val["label"].values

# Compare methods at approximately 85% candidate recall
target_recall = 0.85

def evaluate_scores(scores):
    precision, recall, thresholds = precision_recall_curve(
        y_val, scores
    )

    # Find thresholds meeting the recall requirement
    valid = np.where(recall[:-1] >= target_recall)[0]

    if len(valid) == 0:
        return None

    # Highest precision while maintaining target recall
    best = valid[np.argmax(precision[valid])]
    threshold = thresholds[best]

    predictions = (scores >= threshold).astype(int)

    return (
        float(threshold),
        float(precision[best]),
        float(recall[best]),
        float(f1_score(y_val, predictions, zero_division=0))
    )

results = []

# Baseline: BCA-Net confidence only
baseline = evaluate_scores(val["score"].values)

results.append(("BCA-Net score only", baseline))

# Train each Random Forest
for name, features in experiments.items():

    X_train = train[features]
    X_val = val[features]

    if X_train.isnull().any().any() or X_val.isnull().any().any():
        raise ValueError("Missing feature values in " + name)

    rf = RandomForestClassifier(
        class_weight="balanced",
        max_depth=20,
        min_samples_leaf=2,
        min_samples_split=5,
        n_estimators=200,
        random_state=42
    )

    rf.fit(X_train, y_train)

    probabilities = rf.predict_proba(X_val)[:, 1]
    result = evaluate_scores(probabilities)

    results.append((name, result))

# Print comparison
print("\nFeature Ablation Results")
print("Target candidate recall: {:.0%}".format(target_recall))
print("-" * 75)

print("{:<24} {:>10} {:>10} {:>10} {:>10}".format(
    "Experiment", "Threshold", "Precision", "Recall", "F1"
))

for name, result in results:
    if result is None:
        print(name, "No valid threshold")
        continue

    threshold, precision, recall, f1 = result

    print("{:<24} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f}".format(
        name, threshold, precision, recall, f1
    ))