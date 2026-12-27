import os
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "outputs", "expansion")

features = [
    "score",
    "class_id",
    "green_fraction",
    "edge_density",
    "texture_std",
    "edge_orientation_coherence"
]

for size in [10, 25, 50]:

    train_path = os.path.join(
        DATA_DIR, "train_labeled_{}.csv".format(size)
    )
    test_path = os.path.join(
        DATA_DIR, "test_labeled_{}.csv".format(size)
    )

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    X_train = df_train[features]
    y_train = df_train["label"]

    X_test = df_test[features]
    y_test = df_test["label"]

    # Check that all feature values are valid
    if X_train.isnull().any().any() or X_test.isnull().any().any():
        raise ValueError(
            "Missing feature values for {}% expansion".format(size)
        )

    classifier = RandomForestClassifier(
        class_weight="balanced",
        max_depth=20,
        min_samples_leaf=2,
        min_samples_split=5,
        n_estimators=200,
        random_state=42
    )

    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)

    print("\nExpansion: {}%".format(size))
    print("-------------------------")
    print("Accuracy:  {:.3f}".format(
        accuracy_score(y_test, y_pred)
    ))
    print("Precision: {:.3f}".format(
        precision_score(y_test, y_pred, zero_division=0)
    ))
    print("Recall:    {:.3f}".format(
        recall_score(y_test, y_pred, zero_division=0)
    ))
    print("F1-score:  {:.3f}".format(
        f1_score(y_test, y_pred, zero_division=0)
    ))