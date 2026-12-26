# =============================================================
# FlyWise - Final comparison (Module A, part 2)
# Owner: Kamran
# Takes the BEST KNN and the BEST Random Forest, trains both on the
# same training data, and tests them ONCE on the test set,
# next to a baseline that always guesses the average price.
# The model with the lower test MAE gives the prices for route search.
# Run:  py evaluation.py
# =============================================================

import os
import time
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor

from data_prep import get_data, evaluate, CHART_DIR
from knn_model import best_knn
from rf_model import best_rf


def save_plots(name, short, y_test, y_pred):
    """Predicted-vs-actual chart and residual chart for one model."""
    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, y_pred, s=3, alpha=0.3)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
    plt.title(f"{name}: predicted vs actual")
    plt.xlabel("Actual price (INR)")
    plt.ylabel("Predicted price (INR)")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, f"test_{short}_pred_vs_actual.png"))
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.scatter(y_pred, y_test - y_pred, s=3, alpha=0.3)
    plt.axhline(0, color="red")
    plt.title(f"{name}: residuals")
    plt.xlabel("Predicted price (INR)")
    plt.ylabel("Error (actual - predicted)")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, f"test_{short}_residuals.png"))
    plt.close()


def compare_models():
    X_train, X_val, X_test, y_train, y_val, y_test = get_data()
    os.makedirs(CHART_DIR, exist_ok=True)

    models = [
        ("Baseline (average price)", "baseline", DummyRegressor(strategy="mean")),
        ("KNN (best)", "knn", best_knn()),
        ("Random Forest (best)", "rf", best_rf()),
    ]
    print("--- Final results on the TEST set (used only once) ---")
    results = []
    for name, short, model in models:
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        start = time.time()
        y_pred = model.predict(X_test)
        predict_time = time.time() - start

        res = evaluate(name, y_test, y_pred)
        res["Train time (s)"] = round(train_time, 2)
        res["Predict time (s)"] = round(predict_time, 2)
        results.append(res)
        if short != "baseline":
            save_plots(name, short, y_test, y_pred)

    table = pd.DataFrame(results)
    table.to_csv(os.path.join(CHART_DIR, "test_results.csv"), index=False)

    # Bar chart: test MAE of the three models
    plt.figure(figsize=(6, 4))
    plt.bar(table["Model"], table["MAE"], color=["grey", "teal", "darkorange"])
    plt.title("Test MAE (lower is better)")
    plt.ylabel("MAE (INR)")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "test_mae_comparison.png"))
    plt.close()

    best = table.iloc[1:].sort_values("MAE").iloc[0]["Model"]   # skip the baseline row
    print("\nBest model (lowest test MAE):", best)
    return table


if __name__ == "__main__":
    compare_models()
