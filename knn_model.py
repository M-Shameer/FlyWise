# =============================================================
# FlyWise - Module B: KNN Regression
# Owner: M. Shameer
# Idea: to predict a price, find the k most similar flights in the
#       training data and take the average of their prices.
# Experiments (all on the VALIDATION set):
#   1. no scaling vs StandardScaler
#   2. k = 1 to 25 (elbow chart), and k = 3 vs k = 7
#   3. Euclidean vs Manhattan distance, uniform vs distance weights
#   4. 5-fold cross-validation of the best settings
# Run:  py knn_model.py
# =============================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error

from data_prep import get_data, evaluate, CHART_DIR

# Best settings found by running this file (see the printed results).
# The app and evaluation.py use these, so they don't repeat all the experiments.
BEST_K = 2
BEST_METRIC = "manhattan"
BEST_WEIGHTS = "distance"


def build_knn(k=5, metric="euclidean", weights="uniform"):
    """KNN inside a Pipeline. The scaler learns mean and std from training data only."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=k, metric=metric, weights=weights)),
    ])


def best_knn():
    """The final KNN model with the best settings."""
    return build_knn(BEST_K, BEST_METRIC, BEST_WEIGHTS)


def run_experiments():
    X_train, X_val, X_test, y_train, y_val, y_test = get_data()
    os.makedirs(CHART_DIR, exist_ok=True)
    results = []

    # 1. Scaling: KNN measures distance, so big numbers (days_left 1-49)
    #    would count more than 0/1 columns unless we scale
    raw = KNeighborsRegressor().fit(X_train, y_train)
    results.append(evaluate("KNN k=5, no scaling", y_val, raw.predict(X_val)))
    scaled = build_knn().fit(X_train, y_train)
    results.append(evaluate("KNN k=5, with scaling", y_val, scaled.predict(X_val)))

    # 2. Try k = 1 to 25 and keep the validation MAE of each
    k_values = list(range(1, 26))
    maes = []
    for k in k_values:
        model = build_knn(k).fit(X_train, y_train)
        maes.append(mean_absolute_error(y_val, model.predict(X_val)))
    best_k = k_values[int(np.argmin(maes))]
    print("Best k (lowest validation MAE):", best_k)

    plt.figure(figsize=(7, 4))
    plt.plot(k_values, maes, marker="o")
    plt.title("KNN: k vs validation MAE")
    plt.xlabel("k (number of neighbours)")
    plt.ylabel("MAE (INR)")
    plt.savefig(os.path.join(CHART_DIR, "knn_1_k_vs_mae.png"))
    plt.close()

    for k in [3, 7]:                                   # small k vs bigger k
        model = build_knn(k).fit(X_train, y_train)
        results.append(evaluate(f"KNN k={k}", y_val, model.predict(X_val)))

    # 3. Distance type and weights, using the best k
    for metric in ["euclidean", "manhattan"]:
        for weights in ["uniform", "distance"]:
            model = build_knn(best_k, metric, weights).fit(X_train, y_train)
            results.append(evaluate(f"KNN k={best_k} {metric} {weights}",
                                    y_val, model.predict(X_val)))

    # 4. 5-fold cross-validation of the final settings on the training set
    scores = cross_val_score(best_knn(), X_train, y_train, cv=5,
                             scoring="neg_mean_absolute_error")
    print(f"5-fold CV MAE of best KNN: mean = {-scores.mean():.0f}, std = {scores.std():.0f}")

    table = pd.DataFrame(results)
    table.to_csv(os.path.join(CHART_DIR, "knn_validation_results.csv"), index=False)
    print("\nResults saved in", CHART_DIR)


if __name__ == "__main__":
    run_experiments()
