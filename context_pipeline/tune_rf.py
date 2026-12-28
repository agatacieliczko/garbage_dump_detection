import os
import json
import itertools
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_recall_curve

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

# Split by satellite image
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

X_train = train[features]
y_train = train["label"]

X_val = val[features]
y_val = val["label"]

if X_train.isnull().any().any() or X_val.isnull().any().any():
    raise ValueError("Missing feature values found.")

target_recall = 0.85


def evaluate(model):
    probabilities = model.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_val, probabilities
    )

    valid = np.where(recall[:-1] >= target_recall)[0]

    if len(valid) == 0:
        return None

    best_idx = valid[np.argmax(precision[valid])]

    return (
        float(precision[best_idx]),
        float(recall[best_idx]),
        float(thresholds[best_idx])
    )


# Current Random Forest
baseline = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_leaf=2,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

baseline.fit(X_train, y_train)
baseline_result = evaluate(baseline)

print("Current Random Forest")
print("Precision: {:.3f}".format(baseline_result[0]))
print("Recall:    {:.3f}".format(baseline_result[1]))
print("Threshold: {:.3f}".format(baseline_result[2]))


# Hyperparameters to test
depths = [8, 12, 20]
leaf_sizes = [2, 5]
class_weights = [None, "balanced"]
max_features_options = ["sqrt", None]

best_result = None
best_params = None

combinations = list(itertools.product(
    depths,
    leaf_sizes,
    class_weights,
    max_features_options
))

for i, (depth, leaf, weight, max_feat) in enumerate(
    combinations
):
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=depth,
        min_samples_leaf=leaf,
        min_samples_split=5,
        class_weight=weight,
        max_features=max_feat,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)
    result = evaluate(rf)

    if result is None:
        continue

    print(
        "{}/{} | Precision: {:.3f} | Recall: {:.3f}".format(
            i + 1,
            len(combinations),
            result[0],
            result[1]
        )
    )

    if best_result is None or result[0] > best_result[0]:
        best_result = result
        best_params = {
            "n_estimators": 200,
            "max_depth": depth,
            "min_samples_leaf": leaf,
            "min_samples_split": 5,
            "class_weight": weight,
            "max_features": max_feat,
            "random_state": 42
        }


print("\n-----------------------------")
print("CURRENT RF")
print("Precision: {:.3f}".format(baseline_result[0]))
print("Recall:    {:.3f}".format(baseline_result[1]))

print("\nBEST TUNED RF")
print("Precision: {:.3f}".format(best_result[0]))
print("Recall:    {:.3f}".format(best_result[1]))
print("Threshold: {:.3f}".format(best_result[2]))

print("\nBest hyperparameters:")
print(best_params)

# Save settings for later
output_path = os.path.join(
    BASE, "outputs", "rf_tuned_params.json"
)

os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w") as f:
    json.dump(
        {
            "parameters": best_params,
            "threshold": best_result[2],
            "validation_precision": best_result[0],
            "validation_recall": best_result[1]
        },
        f,
        indent=4
    )

print("\nSaved:", output_path)