# FlyWise: Flight Price Predictor & Cheapest Route Planner

AI Lab semester project (CSAI-304), NUML Islamabad, Semester 4A.
Teacher: Ms. Faiqa Rashid. Group: M. Shameer, M. Ahmed.

FlyWise predicts flight ticket prices with two machine learning models (KNN Regression and
Random Forest Regression), then uses the predicted prices as costs in a search algorithm
to find the cheapest route between two cities (A*) and the route with the fewest stops (BFS).

## Modules

| Module | Owner | File | Input -> Output |
|---|---|---|---|
| Data + Price Models | M. Shameer | `data_price.py` | Raw CSV -> cleaned data, charts, trained KNN and Random Forest, metrics, `predict_price()` |
| Route Search + Interface | M. Ahmed | `route_search.py`, `app.py` | `predict_price()` and city coordinates -> BFS and A* routes, Streamlit app |

Each member commits their own module from their own GitHub account.

## Dataset

Kaggle "Flight Price Prediction" by Shubham Bathwal:
https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction

Download `Clean_Dataset.csv` and put it in the `data/` folder. The CSV is not committed to the repo.

## How to run

```
pip install -r requirements.txt
python data_price.py        # cleans the data, makes the charts, trains and compares the models
streamlit run app.py        # opens the FlyWise app in the browser
```

## Project structure

```
FlyWise/
├── data/               # Clean_Dataset.csv goes here (not in git)
├── charts/             # charts saved by data_price.py
├── data_price.py       # Module 1 - M. Shameer
├── route_search.py     # Module 2 - M. Ahmed
├── app.py              # Streamlit interface - M. Ahmed
├── requirements.txt
└── README.md
```
