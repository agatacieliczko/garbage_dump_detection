
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
import os

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load data
df_train = pd.read_csv("train_labeled.csv")
df_test = pd.read_csv("test_labeled.csv")

# Color palette
dark_green = "#3f432c"
brown = "#301900"
pink = "#efbdbd"
dark_blue = "#1c375f"
background = "#e3dfd7"

class_names = {
    0: "Domestic",
    1: "Construction",
    2: "Covered",
    3: "Agriculture"
}

#importance per category
features = ["score", "green_fraction", "edge_density"]

importances = {}

for class_id, class_name in class_names.items():

    df_class = df_train[df_train["class_id"] == class_id]

    X = df_class[features]
    y = df_class["label"]

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42
    )

    classifier.fit(X, y)

    importances[class_name] = classifier.feature_importances_

importance_df = pd.DataFrame(importances, index=features)

print("\nFeature importance per category:")
print(importance_df.round(3))


#RFwithout confidence score
features_no_score = ["class_id", "green_fraction", "edge_density"]

X_train = df_train[features_no_score]
y_train = df_train["label"]

X_test = df_test[features_no_score]
y_test = df_test["label"]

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

print("\nResults: Random Forest without confidence score")

print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.3f}")
print(f"F1-score:  {f1_score(y_test, y_pred, zero_division=0):.3f}")

print("\nClassification report:")
print(classification_report(y_test, y_pred, zero_division=0))

importance_no_score = pd.Series(
    classifier.feature_importances_,
    index=features_no_score
).sort_values(ascending=True)

print("\nFeature importance without score:")
print(importance_no_score.round(3))



#Combined figure
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.patch.set_facecolor(background)

for ax in axes:
    ax.set_facecolor(background)

    ax.grid(
        axis="y",
        color=brown,
        alpha=0.12,
        linestyle="--",
        linewidth=0.6
    )
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(brown)
        spine.set_linewidth(1.2)

    ax.tick_params(colors=brown)

#Feature importance per category
importance_df.plot(
    kind="bar",
    ax=axes[0],
    color=[dark_green, brown, pink, dark_blue][:len(importance_df.columns)],
    width=0.8
)

axes[0].set_title("Feature Importance per Category", color=brown)
axes[0].set_xlabel("Feature", color=brown)
axes[0].set_ylabel("Importance", color=brown)
axes[0].tick_params(axis="x", colors=brown, rotation=0)
axes[0].tick_params(axis="y", colors=brown)
axes[0].legend(title="Category", frameon=False, labelcolor=brown)

#Feature importance without score
axes[1].bar(
    importance_no_score.index,
    importance_no_score.values,
    color=[dark_green, pink, dark_blue],
    width=0.6
)

axes[1].set_title("Feature Importance Without Score", color=brown)
axes[1].set_xlabel("Feature", color=brown)
axes[1].set_ylabel("Importance", color=brown)
axes[1].tick_params(axis="x", colors=brown, rotation=0)
axes[1].tick_params(axis="y", colors=brown)

fig.suptitle(
    "Random Forest Feature Analysis",
    fontsize=16,
    color=brown
)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "RF_feature_analysis.png"),
    dpi=300,
    facecolor=background,
    bbox_inches="tight"
)

plt.show()
