# FlyWise: Flight Price Predictor & Cheapest Route Planner

AI Lab semester project (CSAI-304), NUML Islamabad, Semester 4A.
Teacher: Ms. Faiqa Rashid. Group: M. Shameer, M. Ahmed, Kamran.

FlyWise predicts flight ticket prices with two machine learning models (KNN Regression and
Random Forest Regression). It then uses the predicted prices as edge costs in a graph of cities
and finds the route with the fewest flights (BFS) and the cheapest route (A*).

## Modules

| Module | Owner | Files | Input -> Output |
|---|---|---|---|
| A. Data + final comparison | Kamran | `data_prep.py`, `evaluation.py` | Raw CSV -> cleaned data, charts, 70/15/15 split, `get_data()`; test-set comparison of the models |
| B. KNN Regression + app | M. Shameer | `knn_model.py`, `app.py` | Training data -> scaling, k tuning, distance and weights, 5-fold CV; Streamlit app that connects everything |
| C. Random Forest + route search | M. Ahmed | `rf_model.py`, `route_search.py` | Training data -> 100 vs 300 trees; predicted prices -> BFS and A* routes |

Each member commits their own files from their own GitHub account.

## Dataset

Kaggle "Flight Price Prediction" by Shubham Bathwal:
https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction

Download `Clean_Dataset.csv` and put it in the `data/` folder. The CSV is not committed to the repo.

## How to run (Windows, PowerShell)

```powershell
py -m pip install -r requirements.txt
py data_prep.py          # cleans the data, saves 5 charts, shows the split sizes
py knn_model.py          # KNN experiments on the validation set
py rf_model.py           # Random Forest: 100 vs 300 trees
py evaluation.py         # final test-set comparison + plots
py route_search.py       # BFS vs A* on 10 trips
py -m streamlit run app.py
```

## Results (test set, 7,500 flights)

| Model | MAE (Rs) | RMSE (Rs) | R² |
|---|---|---|---|
| Baseline (always the average price) | 19,962 | 22,862 | 0.000 |
| KNN (k=2, Manhattan, distance weights, scaled) | 2,281 | 4,661 | 0.958 |
| Random Forest (100 trees) | 1,683 | 3,395 | 0.978 |

Random Forest has the lowest error, so it gives the edge prices for route search.
Example: Air India, Economy, 15 days left, Delhi -> Chennai: direct flight Rs 11,254,
but A* finds Delhi -> Hyderabad -> Chennai for Rs 9,368.

## Project structure

```
FlyWise/
├── data/               # Clean_Dataset.csv goes here (not in git)
├── charts/             # charts and result tables saved by the scripts
├── data_prep.py        # Module A - Kamran
├── evaluation.py       # Module A - Kamran
├── knn_model.py        # Module B - M. Shameer
├── app.py              # Module B - M. Shameer
├── rf_model.py         # Module C - M. Ahmed
├── route_search.py     # Module C - M. Ahmed
├── requirements.txt
└── README.md
```
