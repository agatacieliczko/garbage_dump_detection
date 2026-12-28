
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve
)


# ==========================================
# 1. Load data
# ==========================================

BASE = os.path.dirname(os.path.abspath(__file__))

train = pd.read_csv(os.path.join(BASE, "train_labeled.csv"))
test = pd.read_csv(os.path.join(BASE, "test_labeled.csv"))

OUTPUT_DIR = os.path.join(BASE, "outputs")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

os.makedirs(PLOT_DIR, exist_ok=True)

y_train = train["label"].values
y_test = test["label"].values


# ==========================================
# 2. Feature combinations
# ==========================================

experiments = {
    "RF score only": [
        "score"
    ],
    "RF + green": [
        "score", "green_fraction"
    ],
    "RF + edge": [
        "score", "edge_density"
    ],
    "RF + texture": [
        "score", "texture_std"
    ],
    "RF + orientation": [
        "score", "edge_orientation_coherence"
    ],
    "RF green + edge": [
        "score", "green_fraction", "edge_density"
    ],
    "RF all context": [
        "score",
        "green_fraction",
        "edge_density",
        "texture_std",
        "edge_orientation_coherence"
    ]
}

order = [
    "BCA-Net only",
    "RF score only",
    "RF + green",
    "RF + edge",
    "RF + texture",
    "RF + orientation",
    "RF green + edge",
    "RF all context"
]


# ==========================================
# 3. Train Random Forests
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

    rf.fit(train[features], y_train)

    scores[name] = rf.predict_proba(
        test[features]
    )[:, 1]


# ==========================================
# 4. Evaluate all methods
# ==========================================

TARGET_RETENTION = 0.70
results = []

for name in order:

    probabilities = scores[name]

    # Average precision across all thresholds
    ap = average_precision_score(
        y_test,
        probabilities
    )

    precision, retention, thresholds = (
        precision_recall_curve(
            y_test,
            probabilities
        )
    )

    # Best precision with at least 70% TP retention
    valid = np.where(
        retention[:-1] >= TARGET_RETENTION
    )[0]

    if len(valid) > 0:

        best_idx = valid[
            np.argmax(precision[:-1][valid])
        ]

        best_precision = float(precision[best_idx])
        actual_retention = float(retention[best_idx])
        threshold = float(thresholds[best_idx])

    else:

        best_precision = np.nan
        actual_retention = np.nan
        threshold = np.nan

    results.append({
        "Method": name,
        "Average Precision": ap,
        "Precision at 70% retention (%)":
            best_precision * 100,
        "Actual retention (%)":
            actual_retention * 100,
        "Threshold": threshold
    })


results_df = pd.DataFrame(results)

print("\nRQ3: ALL FEATURE ABLATIONS")
print("-" * 85)

print(
    results_df.round(3).to_string(index=False)
)

csv_path = os.path.join(
    OUTPUT_DIR,
    "RQ3_all_features.csv"
)

results_df.to_csv(csv_path, index=False)

print("\nSaved results:", csv_path)


# ==========================================
# 5. Plot Average Precision
# ==========================================

plot_df = results_df.set_index("Method").loc[order]

colors = [
    "#a6a6a6",  # BCA-Net
    "#748399",  # RF score
    "#78906e",  # Green
    "#bb866a",  # Edge
    "#b9a2c6",  # Texture
    "#8da9b6",  # Orientation
    "#3f432c",  # Green + edge
    "#546e56"   # All context
]

fig, ax = plt.subplots(figsize=(10, 5.5))

bars = ax.barh(
    plot_df.index,
    plot_df["Average Precision"],
    color=colors,
    height=0.58
)

ax.invert_yaxis()

# Values beside bars
for bar in bars:

    value = bar.get_width()

    ax.text(
        value + 0.006,
        bar.get_y() + bar.get_height() / 2,
        "{:.3f}".format(value),
        va="center",
        fontsize=10
    )

# BCA-Net baseline reference
baseline_ap = float(
    plot_df.loc[
        "BCA-Net only", "Average Precision"
    ]
)

ax.axvline(
    baseline_ap,
    color="#777777",
    linestyle="--",
    linewidth=1,
    alpha=0.7
)

ax.set_title(
    "Contribution of Visual Context Features",
    fontsize=14,
    fontweight="normal"
)

ax.set_xlabel(
    "Average precision (candidate-level)",
    fontsize=11
)

ax.set_xlim(
    0,
    min(
        1.05,
        plot_df["Average Precision"].max() + 0.07
    )
)

ax.grid(axis="x", alpha=0.12)
ax.set_axisbelow(True)

for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)

ax.tick_params(axis="y", length=0)

plt.tight_layout()

plot_path = os.path.join(
    PLOT_DIR,
    "RQ3_all_features.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved plot:", plot_path)
