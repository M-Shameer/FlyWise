# =============================================================
# FlyWise - Module C (part 1): Random Forest Regression
# Owner: M. Ahmed
# Idea: build many decision trees, each on a random part of the
#       training data, and average their predictions.
# Experiment (on the VALIDATION set): 100 trees vs 300 trees
# No scaling is needed: a tree splits on one column at a time
# (e.g. "days_left < 3?"), it never measures distance.
# Run:  py rf_model.py
# =============================================================

import os
import time
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from data_prep import get_data, evaluate, CHART_DIR

# Result of running this file: 300 trees was only about Rs 7 better in MAE
# than 100 trees, but took 3 times longer to train. So we keep 100 trees.
BEST_TREES = 100


def build_rf(n_trees=100):
    # n_jobs=-1 uses all CPU cores; random_state=42 gives the same forest every run
    return RandomForestRegressor(n_estimators=n_trees, random_state=42, n_jobs=-1)


def best_rf():
    """The final Random Forest with the best number of trees."""
    return build_rf(BEST_TREES)


def run_experiments():
    X_train, X_val, X_test, y_train, y_val, y_test = get_data()
    os.makedirs(CHART_DIR, exist_ok=True)
    results = []

    for n_trees in [100, 300]:
        start = time.time()
        model = build_rf(n_trees).fit(X_train, y_train)
        seconds = time.time() - start
        res = evaluate(f"Random Forest {n_trees} trees", y_val, model.predict(X_val))
        res["Train time (s)"] = round(seconds, 1)
        results.append(res)
        print(f"   training took {seconds:.1f} seconds")

    pd.DataFrame(results).to_csv(os.path.join(CHART_DIR, "rf_validation_results.csv"), index=False)
    print("\nResults saved in", CHART_DIR)


if __name__ == "__main__":
    run_experiments()
