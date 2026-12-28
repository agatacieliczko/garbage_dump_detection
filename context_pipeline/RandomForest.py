import numpy as numpy
import pandas as pd
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, classification_report, classification_report
from sklearn.ensemble import RandomForestClassifier
import os

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

#load csv
df_train = pd.read_csv("train_labeled.csv")
features = [
    "score",
    "class_id",
    "green_fraction",
    "edge_density",
    "texture_std",
    "edge_orientation_coherence"
]
X_train = df_train[features]
y_train = df_train["label"]

#show class imbalance
print("Class distribution")
print("-----------------")
print(df_train["class_name"].value_counts())

#show label class imbalance
print("\n")
print("Label class distribution")
print("-----------------")
print(y_train.map({0: "False positive",1: "True positive"}).value_counts())

#Load test set'
df_test = pd.read_csv("test_labeled.csv")
features = [
    "score",
    "class_id",
    "green_fraction",
    "edge_density",
    "texture_std",
    "edge_orientation_coherence"
]
X_test = df_test[features]
y_test = df_test["label"]



#predict
#tuned via tuning.py
classifier = RandomForestClassifier(
    n_estimators=1000,
    max_depth=12,
    min_samples_leaf=2,
    min_samples_split=5,
    class_weight=None,
    max_features="sqrt",
    random_state=42,
    n_jobs=4
)
classifier.fit(X_train, y_train)
probabilities = classifier.predict_proba(X_test)[:, 1]
y_pred = (probabilities >= 0.360626).astype(int)

# Detection-level evaluation

df_test["pred_label"] = y_pred

# Keep detections accepted by the Random Forest
kept = df_test[df_test["pred_label"] == 1]

# Count retained true and false positives
tp = (kept["label"] == 1).sum()
fp = (kept["label"] == 0).sum()

# Total annotated dumpsites in the test dataset
total_gt = 906

precision = tp / float(tp + fp) if tp + fp > 0 else 0
recall = tp / float(total_gt)
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0 else 0
)

print("\nBCA-Net + Random Forest")
print("-------------------------")
print("True positives:", tp)
print("False positives:", fp)
print("Precision: {:.2f}%".format(precision * 100))
print("Recall: {:.2f}%".format(recall * 100))
print("F1-score: {:.2f}%".format(f1 * 100))

# Original BCA-Net at the same candidate score cutoff (0.01)

bca_tp = (df_test["label"] == 1).sum()
bca_fp = (df_test["label"] == 0).sum()

bca_precision = bca_tp / float(bca_tp + bca_fp)
bca_recall = bca_tp / float(total_gt)

print("\nOriginal BCA-Net (score >= 0.01)")
print("-------------------------")
print("True positives:", bca_tp)
print("False positives:", bca_fp)
print("Precision: {:.2f}%".format(bca_precision * 100))
print("Recall: {:.2f}%".format(bca_recall * 100))

# Compare BCA-Net confidence-only filtering
# at approximately the same recall as Random Forest

target_recall = recall  # RF detection recall (0.5563)

best_result = None

for threshold in sorted(df_test["score"].unique()):

    selected = df_test[df_test["score"] >= threshold]

    tp_bca = (selected["label"] == 1).sum()
    fp_bca = (selected["label"] == 0).sum()

    precision_bca = (
        tp_bca / float(tp_bca + fp_bca)
        if tp_bca + fp_bca > 0 else 0
    )

    recall_bca = tp_bca / float(total_gt)

    # Keep baseline recall at least as high as RF recall
    if recall_bca >= target_recall:

        if (
            best_result is None
            or precision_bca > best_result[1]
        ):
            best_result = (
                threshold,
                precision_bca,
                recall_bca,
                tp_bca,
                fp_bca
            )

if best_result is not None:
    print("\nBCA-Net at matched recall")
    print("-------------------------")
    print("Score threshold: {:.4f}".format(best_result[0]))
    print("True positives:", best_result[3])
    print("False positives:", best_result[4])
    print("Precision: {:.2f}%".format(best_result[1] * 100))
    print("Recall: {:.2f}%".format(best_result[2] * 100))






#change predictions for detections w a certain score
df_test["pred_label"] = y_pred
df_test["score"]



#add predictions
df_test["pred_label"] = y_pred
positive_detections = df_test[df_test["pred_label"] == 1]

#score distr plot

dark_green = "#3f432c"
brown = "#301900"
pink = "#efbdbd"
dark_blue = "#1c375f"
background = "#e3dfd7"
plt.figure(figsize=(8, 5))

fig = plt.gcf()
ax = plt.gca()

fig.patch.set_facecolor(background)
ax.set_facecolor(background)

for label, name, color in [
    (1, "True detections", pink),
    (0, "False detections", dark_green)
]:
    scores = positive_detections[positive_detections["label"] == label]["score"]
    ax.hist(scores, bins=30, alpha=0.6, label=name, color=color)

ax.set_xlabel("Confidence score", color=brown)
ax.set_ylabel("Number of detections", color=brown)
ax.set_title("Score Distribution of BCA-Net Detections", color=brown)

ax.tick_params(colors=brown)

for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_color(brown)
    spine.set_linewidth(1.2)

ax.grid(axis="y", color=brown, alpha=0.12, linestyle="--", linewidth=0.6)
ax.set_axisbelow(True)

ax.legend(frameon=False, labelcolor=brown)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Score_distribution.png"), dpi=300, facecolor=background, bbox_inches="tight")
plt.show()


class_names = {
    0: "domestic",
    1: "construction",
    2: "covered",
    3: "agriculture"}


#per class results
for class_id in X_test["class_id"].unique():

    mask = X_test["class_id"] == class_id

    y_true_class = y_test[mask]
    y_pred_class = y_pred[mask]

    print(f"\nResults for class {class_names[class_id]}")
    print(classification_report(y_true_class, y_pred_class))


#see scores
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')
recall = recall_score(y_test, y_pred)
print(f'Recall: {recall * 100:.2f}%')
print(classification_report(y_test, y_pred))

conf_matrix = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='g', cmap='Blues', cbar=False)

plt.title('Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.savefig(os.path.join(OUTPUT_DIR, "Confusion_matrix.png"), dpi=300, facecolor=background, bbox_inches="tight")
plt.show()



#class imbalance plot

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

df_combined = pd.concat([df_train, df_test], ignore_index=True)

distribution = (
    df_combined.groupby(["class_id", "label"])
    .size()
    .unstack(fill_value=0)
)

distribution = distribution.rename(columns={
    0: "False detections",
    1: "True detections"
})

distribution.index = [class_names[i] for i in distribution.index]

fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_facecolor(background)
ax.set_facecolor(background)

distribution.plot(
    kind="bar",
    ax=ax,
    color=[dark_green, pink],
    width=0.75
)

for container in ax.containers:
    for bar in container:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 3,
            f"{int(height)}",
            ha="center",
            va="bottom",
            color=brown,
            fontsize=9
        )

ax.set_title("Distribution of True and False Detections per category", color=brown)
ax.set_xlabel("Garbage category", color=brown)
ax.set_ylabel("Number of detections", color=brown)

ax.tick_params(colors=brown)
ax.tick_params(axis="x", rotation=0)

for spine in ax.spines.values():
    spine.set_color(brown)
    spine.set_linewidth(1.2)

ax.grid(axis="y", color=brown, alpha=0.12, linestyle="--", linewidth=0.6)
ax.set_axisbelow(True)

ax.legend(frameon=False, labelcolor=brown)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Class_imbalance.png"), dpi=300, facecolor=background, bbox_inches="tight")
plt.show()