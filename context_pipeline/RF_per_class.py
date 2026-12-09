
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier


#To train separate RFs per category
df_train = pd.read_csv("train_labeled.csv")

features = ["score", "green_fraction", "edge_density"]

class_names = {
    0: "Domestic",
    1: "Construction",
    2: "Covered",
    3: "Agriculture"
}

importances = {}

for class_id, class_name in class_names.items():

    df_class = df_train[df_train["class_id"] == class_id]

    X = df_class[features]
    y = df_class["label"]

    if y.nunique() < 2:
        continue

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

importance_df = pd.DataFrame(
    importances,
    index=features
)

print(importance_df.round(3))

importance_df.plot(kind="bar", figsize=(10, 6))

plt.title("Feature Importance per class")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.xticks(rotation=0)
plt.legend(title="Category")
plt.tight_layout()
plt.savefig("Feature_importance_per_class.png", dpi=300)
plt.show()
