import os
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

# Same image-level validation split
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
results = []

for trees in [200, 500, 1000]:
    for depth in [12, 20, None]:
        for leaf in [1, 2, 5]:

            rf = RandomForestClassifier(
                n_estimators=trees,
                max_depth=depth,
                min_samples_leaf=leaf,
                min_samples_split=5,
                class_weight=None,
                max_features="sqrt",
                random_state=42,
                n_jobs=4
            )

            rf.fit(X_train, y_train)

            probabilities = rf.predict_proba(X_val)[:, 1]

            precision, recall, thresholds = precision_recall_curve(
                y_val, probabilities
            )

            valid = np.where(recall[:-1] >= target_recall)[0]
            best = valid[np.argmax(precision[valid])]

            result = {
                "trees": trees,
                "depth": depth,
                "leaf": leaf,
                "precision": float(precision[best]),
                "recall": float(recall[best]),
                "threshold": float(thresholds[best])
            }

            results.append(result)

            print(
                "Trees={} Depth={} Leaf={} | "
                "Precision={:.3f} Recall={:.3f}".format(
                    trees, depth, leaf,
                    result["precision"], result["recall"]
                )
            )

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "precision", ascending=False
)

print("\nBEST 5 CONFIGURATIONS")
print(results_df.head(5).to_string(index=False))

output = os.path.join(BASE, "outputs", "rf_large_results.csv")
os.makedirs(os.path.dirname(output), exist_ok=True)
results_df.to_csv(output, index=False)

print("\nSaved:", output)