import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report


#load data
df_train = pd.read_csv("train_labeled.csv")
df_test = pd.read_csv("test_labeled.csv")

features = ["score", "class_id", "green_fraction", "edge_density"]

X_train = df_train[features]
y_train = df_train["label"]

X_test = df_test[features]
y_test = df_test["label"]


models = {}


#baseline RF
baseline = RandomForestClassifier(n_estimators=100, random_state=42)

baseline.fit(X_train, y_train)
models["Baseline"] = baseline


#RF with class weights set to balanced
weighted = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

weighted.fit(X_train, y_train)
models["Balanced"] = weighted


#HPO w cross validation
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2, 5],
    "class_weight": [None, "balanced"]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
)

grid_search.fit(X_train, y_train)

models["Tuned"] = grid_search.best_estimator_

print("\nBest hyperparameters:")
print(grid_search.best_params_)
print(f"Best cross-val F1-score: {grid_search.best_score_:.3f}")


#compare models
results = []

for name, model in models.items():
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0)
    })

results_df = pd.DataFrame(results).set_index("Model")


class_names = {
    0: "domestic",
    1: "construction",
    2: "covered",
    3: "agriculture"}

print("\nModel comparison:")
print(results_df.round(3))

for name, model in models.items():
    predictions = model.predict(X_test)

    print(f"\nResults: {name}")
    print(classification_report(y_test, predictions, zero_division=0))

