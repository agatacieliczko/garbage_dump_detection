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

# Split by IMAGE, not individual detections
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
    n_estimators=200,
    max_depth=20,
    min_samples_leaf=2,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42
)

rf.fit(train[features], train["label"])

# Probability that a detection is correct
probabilities = rf.predict_proba(val[features])[:, 1]

print("Threshold  Precision  Recall  F1")

for threshold in np.arange(0.2, 0.91, 0.1):
    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        val["label"], predictions, zero_division=0
    )
    recall = recall_score(
        val["label"], predictions, zero_division=0
    )
    f1 = f1_score(
        val["label"], predictions, zero_division=0
    )

    print("{:.1f}        {:.3f}      {:.3f}   {:.3f}".format(
        threshold, precision, recall, f1
    ))