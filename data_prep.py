# =============================================================
# FlyWise - Module A: Data preparation
# Owner: Kamran
# What this file does:
#   1. load_clean_data()  -> reads the CSV and cleans it
#   2. make_charts()      -> saves 5 EDA charts in charts/
#   3. get_data()         -> 50,000-row sample, one-hot encoding,
#                            70/15/15 split (used by BOTH models)
#   4. make_input_row()   -> turns one flight into a model input row
#   5. evaluate()         -> MAE, RMSE, R2 (shared by every model)
# Run:  py data_prep.py
# =============================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # save charts as files, no pop-up windows
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = os.path.join("data", "Clean_Dataset.csv")
CHART_DIR = "charts"
SAMPLE_SIZE = 50000                   # KNN is slow on 300k rows, so we use 50k
RANDOM_STATE = 42                     # same random rows and split on every run

# Text columns that need one-hot encoding, and number columns used as they are
CATEGORY_COLS = ["airline", "source_city", "destination_city", "departure_time", "class"]
NUMBER_COLS = ["stops", "duration", "days_left"]
TARGET = "price"


def load_clean_data(path=DATA_PATH):
    """Read the CSV and return the cleaned DataFrame."""
    df = pd.read_csv(path)

    # Drop columns that do not help the prediction:
    # the old index, the flight code (like UK-810) and arrival time
    df = df.drop(columns=["Unnamed: 0", "flight", "arrival_time"])

    df = df.dropna()                  # remove rows with missing values (there are none)
    df = df.drop_duplicates()         # remove repeated rows

    # 'stops' is text, so turn it into numbers
    df["stops"] = df["stops"].map({"zero": 0, "one": 1, "two_or_more": 2})
    return df


def make_charts(df):
    """Save 5 simple charts that show what affects the price."""
    os.makedirs(CHART_DIR, exist_ok=True)

    # 1. How prices are spread
    plt.figure(figsize=(7, 4))
    plt.hist(df[TARGET], bins=50, color="teal")
    plt.title("Price distribution")
    plt.xlabel("Price (INR)")
    plt.ylabel("Number of flights")
    plt.savefig(os.path.join(CHART_DIR, "data_1_price_distribution.png"))
    plt.close()

    # 2. Average price by airline
    plt.figure(figsize=(7, 4))
    df.groupby("airline")[TARGET].mean().sort_values().plot(kind="bar", color="darkorange")
    plt.title("Average price by airline")
    plt.ylabel("Average price (INR)")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "data_2_price_by_airline.png"))
    plt.close()

    # 3. Economy vs Business (box plot)
    plt.figure(figsize=(5, 4))
    df.boxplot(column=TARGET, by="class")
    plt.title("Price: Economy vs Business")
    plt.suptitle("")
    plt.ylabel("Price (INR)")
    plt.savefig(os.path.join(CHART_DIR, "data_3_price_by_class.png"))
    plt.close()

    # 4. Average price vs days left before the flight
    plt.figure(figsize=(7, 4))
    df.groupby("days_left")[TARGET].mean().plot(color="crimson")
    plt.title("Average price vs days left")
    plt.xlabel("Days left before the flight")
    plt.ylabel("Average price (INR)")
    plt.savefig(os.path.join(CHART_DIR, "data_4_price_vs_days_left.png"))
    plt.close()

    # 5. Average price by number of stops
    plt.figure(figsize=(5, 4))
    df.groupby("stops")[TARGET].mean().plot(kind="bar", color="olive")
    plt.title("Average price by stops")
    plt.xlabel("Stops (0 = non-stop)")
    plt.ylabel("Average price (INR)")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "data_5_price_by_stops.png"))
    plt.close()


def encode(df):
    """One-hot encode the text columns. Returns X (inputs) and y (price)."""
    X = df[CATEGORY_COLS + NUMBER_COLS]
    X = pd.get_dummies(X, columns=CATEGORY_COLS, dtype=int)   # e.g. airline_Vistara = 1 or 0
    y = df[TARGET]
    return X, y


def get_data():
    """The 'handshake' function. Both models call this, so they get the same data."""
    df = load_clean_data()
    df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)
    X, y = encode(df)

    # 70% train, then split the other 30% in half: 15% validation, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_input_row(columns, source, destination, airline, flight_class,
                   days_left, departure_time, stops, duration):
    """Turn one flight's details into a one-row table with the same columns as training."""
    row = pd.DataFrame([{
        "airline": airline, "source_city": source, "destination_city": destination,
        "departure_time": departure_time, "class": flight_class,
        "stops": stops, "duration": duration, "days_left": days_left,
    }])
    row = pd.get_dummies(row, columns=CATEGORY_COLS, dtype=int)
    return row.reindex(columns=columns, fill_value=0)    # missing columns become 0


def evaluate(name, y_true, y_pred):
    """Print and return MAE, RMSE and R2 for one model."""
    mae = mean_absolute_error(y_true, y_pred)             # average error in rupees
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))    # like MAE but big errors count more
    r2 = r2_score(y_true, y_pred)                         # 1 = perfect, 0 = no better than the average
    print(f"{name:38s} MAE={mae:7.0f}  RMSE={rmse:7.0f}  R2={r2:.3f}")
    return {"Model": name, "MAE": round(mae), "RMSE": round(rmse), "R2": round(r2, 3)}


if __name__ == "__main__":
    raw = pd.read_csv(DATA_PATH)
    print("Raw data:", raw.shape)
    print(raw.head())
    print("\nMissing values:\n", raw.isnull().sum())

    df = load_clean_data()
    print("\nAfter cleaning:", df.shape)
    print(df.describe())

    make_charts(df)
    print("\n5 charts saved in", CHART_DIR)

    X_train, X_val, X_test, y_train, y_val, y_test = get_data()
    print("Train:", X_train.shape, " Validation:", X_val.shape, " Test:", X_test.shape)
