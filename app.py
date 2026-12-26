# =============================================================
# FlyWise - Streamlit app (Module B, part 2)
# Owner: M. Shameer
# Connects all modules:
#   data_prep.py    -> cleaned data, training data, input rows
#   knn_model.py    -> best KNN
#   rf_model.py     -> best Random Forest
#   route_search.py -> BFS and A*
# Pages: Explore data | Predict price | Plan trip | Model results
# Run:  py -m streamlit run app.py
# =============================================================

import os
import streamlit as st
import pandas as pd

from data_prep import (load_clean_data, get_data, make_charts, make_input_row,
                       evaluate, CHART_DIR)
from knn_model import best_knn
from rf_model import best_rf
from route_search import plan_trip, CITY_COORDS

st.set_page_config(page_title="FlyWise", layout="wide")
st.title("FlyWise: Flight Price Predictor & Cheapest Route Planner")
st.caption("AI Lab semester project. Prices are predictions from Indian flight data (Kaggle).")


# @st.cache_resource runs this only once; after that Streamlit reuses the result,
# so the models are not retrained every time we click something.
@st.cache_resource
def prepare():
    df = load_clean_data()
    X_train, X_val, X_test, y_train, y_val, y_test = get_data()
    knn = best_knn().fit(X_train, y_train)
    rf = best_rf().fit(X_train, y_train)
    return df, X_train.columns, X_test, y_test, knn, rf


df, columns, X_test, y_test, knn, rf = prepare()

CITIES = list(CITY_COORDS)
AIRLINES = sorted(df["airline"].unique())
TIMES = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]

page = st.radio("Page", ["Explore data", "Predict price", "Plan trip", "Model results"],
                horizontal=True)

# ---------------- Page 1: Explore data ----------------
if page == "Explore data":
    st.write(f"{len(df):,} flights after cleaning, between {len(CITIES)} cities "
             f"and {len(AIRLINES)} airlines.")
    st.dataframe(df.head(10))
    if not os.path.exists(os.path.join(CHART_DIR, "data_1_price_distribution.png")):
        make_charts(df)                     # make the charts the first time
    charts = ["data_1_price_distribution", "data_2_price_by_airline", "data_3_price_by_class",
              "data_4_price_vs_days_left", "data_5_price_by_stops"]
    cols = st.columns(2)
    for i, name in enumerate(charts):
        cols[i % 2].image(os.path.join(CHART_DIR, name + ".png"))

# ---------------- Page 2: Predict price ----------------
elif page == "Predict price":
    c1, c2, c3 = st.columns(3)
    source = c1.selectbox("From", CITIES, index=0)
    destination = c1.selectbox("To", CITIES, index=1)
    flight_class = c2.selectbox("Class", ["Economy", "Business"])
    # Only Air India and Vistara have Business class in the data
    airlines = AIRLINES if flight_class == "Economy" else ["Air_India", "Vistara"]
    airline = c2.selectbox("Airline", airlines)
    stops = c3.selectbox("Stops", [0, 1, 2])
    days_left = c3.slider("Days before the flight", 1, 49, 15)
    departure_time = c3.selectbox("Departure time", TIMES, index=1)

    if source == destination:
        st.warning("Please choose two different cities.")
    else:
        # Typical duration of this route with this many stops (median from the data)
        same = df[(df.source_city == source) & (df.destination_city == destination)
                  & (df.stops == stops)]
        duration = same["duration"].median() if len(same) else df["duration"].median()

        row = make_input_row(columns, source, destination, airline, flight_class,
                             days_left, departure_time, stops, duration)
        knn_price = knn.predict(row)[0]
        rf_price = rf.predict(row)[0]
        m1, m2 = st.columns(2)
        m1.metric("KNN prediction", f"Rs {knn_price:,.0f}")
        m2.metric("Random Forest prediction", f"Rs {rf_price:,.0f}")
        st.caption(f"Typical duration used: {duration:.1f} hours. "
                   "Random Forest had the lower test error, so it is the one we trust more.")

# ---------------- Page 3: Plan trip ----------------
elif page == "Plan trip":
    c1, c2, c3 = st.columns(3)
    source = c1.selectbox("From", CITIES, index=0)
    destination = c1.selectbox("To", CITIES, index=5)
    flight_class = c2.selectbox("Class", ["Economy", "Business"])
    airlines = AIRLINES if flight_class == "Economy" else ["Air_India", "Vistara"]
    airline = c2.selectbox("Airline", airlines, index=airlines.index("Air_India"))
    days_left = c3.slider("Days before the flight", 1, 49, 15)
    departure_time = c3.selectbox("Departure time", TIMES, index=1)

    if source == destination:
        st.warning("Please choose two different cities.")
    else:
        r = plan_trip(df, rf, columns, source, destination, airline,
                      flight_class, days_left, departure_time)
        st.write("Edge prices come from the Random Forest. Only this airline's non-stop "
                 "flights are edges in the graph.")
        a, b, c = st.columns(3)
        if r["direct_cost"]:
            a.metric("Direct flight", f"Rs {r['direct_cost']:,.0f}")
        else:
            a.metric("Direct flight", "None")
        if r["bfs"]:
            b.metric("BFS: fewest flights", f"Rs {r['bfs_cost']:,.0f}")
            b.write(" -> ".join(r["bfs"]))
        if r["astar"]:
            c.metric("A*: cheapest route", f"Rs {r['astar_cost']:,.0f}")
            c.write(" -> ".join(r["astar"]))
        if not r["bfs"]:
            st.error("This airline has no way to reach that city.")

        st.subheader("Graph used (non-stop flights of this airline)")
        edges = [{"From": s, "To": d, "Predicted price": round(p)}
                 for (s, d), p in r["costs"].items()]
        st.dataframe(pd.DataFrame(edges))

# ---------------- Page 4: Model results ----------------
else:
    st.write("Both models are trained on the same 35,000 flights and tested on the "
             "same 7,500 test flights they never saw.")
    results = [evaluate("KNN (best)", y_test, knn.predict(X_test)),
               evaluate("Random Forest (best)", y_test, rf.predict(X_test))]
    st.dataframe(pd.DataFrame(results))
    st.write("MAE and RMSE are in rupees (lower is better). R2 close to 1 is better.")
    for name in ["test_mae_comparison", "test_knn_pred_vs_actual", "test_rf_pred_vs_actual",
                 "knn_1_k_vs_mae"]:
        path = os.path.join(CHART_DIR, name + ".png")
        if os.path.exists(path):
            st.image(path, width=500)
        else:
            st.caption(f"{name}.png not found: run py evaluation.py and py knn_model.py first.")
