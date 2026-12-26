# FlyWise viva notes

Each member reads their own section until they can explain every line without notes.
Everyone should also know the "Whole project" section.

---

## Whole project (everyone)

**In one line:** we predict flight prices with KNN and Random Forest, then use the predicted
prices as costs in a city graph to find the cheapest route (A*) and the fewest-flights route (BFS).

**Flow of the code:**
`data_prep.get_data()` → both models train on the same data → `evaluation.py` tests both once →
the better model (Random Forest) predicts each edge price → `route_search.py` runs BFS and A* →
`app.py` shows everything.

**Why the same data for both models?** So the comparison is fair. Same 50,000 rows,
same `random_state=42`, same 70/15/15 split.

**Train / validation / test:**
- Train (70%, 35,000 rows): the model learns from it.
- Validation (15%, 7,500): we choose settings on it (k, distance, trees).
- Test (15%, 7,500): used only once at the end, so the final score is honest.

**Metrics:**
- MAE = average of |actual − predicted|, in rupees. "On average we are off by Rs 1,683."
- RMSE = square root of the average squared error. Big mistakes count more, so RMSE ≥ MAE.
- R² = how much of the price variation the model explains. 1 is perfect, 0 means no better than guessing the average.

**Baseline:** `DummyRegressor(strategy="mean")` always predicts the average training price.
A real model must beat it. Ours: baseline MAE 19,962 vs Random Forest 1,683.

---

## Module A: Kamran (data_prep.py, evaluation.py)

**Cleaning steps and why:**
1. Drop `Unnamed: 0` (just a row number), `flight` (a code like UK-810, too many unique values)
   and `arrival_time` (it mostly repeats departure time + duration).
2. `dropna()`: remove missing values (the data had none, we checked with `isnull().sum()`).
3. `drop_duplicates()`: after dropping the flight code, some rows became identical.
   300,153 → 296,500 rows.
4. `stops`: text "zero/one/two_or_more" → 0/1/2, because models need numbers.

**One-hot encoding** (`pd.get_dummies`): airline, cities, departure time and class are text with
no order. Each value becomes its own 0/1 column, e.g. `airline_Vistara = 1`. We don't number them
1, 2, 3 because that would tell the model Vistara > SpiceJet, which means nothing.
Result: 29 input columns.

**Why a 50,000-row sample?** KNN compares every test flight with every training flight, so it is
slow on 300k rows. `random_state=42` makes it the same sample every time.

**`make_input_row()`:** builds one flight as a table and uses `reindex(columns=..., fill_value=0)`
so it has exactly the same 29 columns as the training data.

**`evaluate()`:** one shared function for MAE, RMSE and R², so every model is scored the same way.

**evaluation.py:** fits baseline, best KNN and best Random Forest on the training set, predicts the
test set once, saves the results table, predicted-vs-actual and residual plots, and a bar chart.

**Likely questions:**
- *Why not use the test set to choose k?* Then the test score would be too optimistic; the model
  would be tuned to those exact rows.
- *What does a residual plot show?* Error (actual − predicted) for each prediction. Points around 0
  with no pattern = good. Our errors grow for expensive (Business) tickets.
- *Why do the charts show Business so much higher?* Business fares average about Rs 52,600 vs Rs 6,600 for Economy, about 8 times more.
  This is the strongest pattern in the data.

---

## Module B: M. Shameer (knn_model.py, app.py)

**KNN regression:** to predict a price, find the k training flights closest to the new flight
and return the average of their prices. There is no training step except storing the data.

**Why scaling (StandardScaler)?** KNN uses distance. `days_left` goes up to 49 and `duration` up to
50, but the one-hot columns are only 0 or 1, so without scaling those two columns would decide
the distance on their own. StandardScaler gives every column mean 0 and standard deviation 1.
Our result: MAE 5,416 without scaling → 2,534 with scaling.

**Why a Pipeline?** The scaler learns the mean and standard deviation from the training data only.
Validation and test data are just transformed with those numbers. This prevents data leakage.

**k tuning:** we tried k = 1 to 25 and plotted validation MAE (elbow chart). Best k = 2.
- Small k: follows the training data closely (low bias, high variance).
- Big k: averages many flights, smoother but can miss patterns (high bias, low variance).
- k = 3 vs k = 7: MAE 2,420 vs 2,670. Our data has many near-identical flights, so a small k works.

**Distance and weights:**
- Euclidean = straight-line distance √(Σ(x−y)²). Manhattan = Σ|x−y|, the sum of the differences.
- Uniform = every neighbour counts the same. Distance = closer neighbours count more.
- Best: Manhattan + distance weights, MAE 2,251 on validation.

**5-fold CV:** split the training data into 5 parts; train on 4 and test on 1, five times.
Mean MAE 2,376 with std 68, so the result is stable, not lucky.

**app.py:**
- `@st.cache_resource` trains the models once; Streamlit reruns the whole file on every click, so
  without it the models would retrain every time.
- `st.radio` makes the 4 pages. `st.selectbox` / `st.slider` read the user's choices.
- Predict page: builds one input row with `make_input_row()` and calls `.predict()` on both models.
  It uses the median duration of that route from the data.
- Business class only lists Air India and Vistara, because only they have Business flights in the data.

**Likely questions:**
- *Why is KNN worse than Random Forest?* Prices jump (Economy vs Business, last-minute booking).
  KNN averages neighbours, so it smooths those jumps; trees can split exactly at them.
- *What happens if k = 1?* It copies the single closest flight's price; very sensitive to noise.

---

## Module C: M. Ahmed (rf_model.py, route_search.py)

**Random Forest:** many decision trees. Each tree is trained on a random sample of the training
rows and looks at random subsets of columns at each split. The forest's prediction is the average of
all trees. Averaging many different trees reduces the mistakes of a single tree (less overfitting).

**Decision tree split:** asks yes/no questions like "class = Business?" or "days_left < 3?" and
picks the question that makes the prices in each side most similar.

**Why no scaling?** A tree compares one column with a threshold. It never measures distance, so the
size of the numbers doesn't matter.

**100 vs 300 trees:** MAE 1,690 vs 1,683. Only Rs 7 better but 3 times slower to train,
so we keep 100 trees.

**route_search.py: the graph**
- Nodes = 6 cities. Edge A → B exists if the chosen airline has a non-stop flight A → B in the data.
- Edge cost = the price the Random Forest predicts for that non-stop flight
  (same class, days left and departure time; duration = median of that route).
- Stored as a dictionary: `graph["Delhi"] = ["Mumbai", "Bangalore", ...]`.

**BFS (fewest flights):** a queue (FIFO) of paths. Take the oldest path, look at its last city,
add each unvisited neighbour as a new path. The first time we reach the goal, that path has the
fewest edges. It ignores price.

**A\* (cheapest):** always expand the path with the smallest `f = g + h`.
- `g` = price paid so far.
- `h` = (cheapest price per km of any edge) × (straight-line km to the goal).
- Every flight costs at least that much per km, and the straight line is the shortest possible
  distance, so `h` never overestimates the real remaining cost (admissible).
  That's why A* returns the cheapest route.
- `closed` set = cities already expanded, so we don't expand them again.
- `distance_km()` uses the haversine formula with the cities' latitude and longitude.

**Example for the viva:** Air India, Economy, 15 days left, Delhi → Chennai.
Direct flight Rs 11,254 (BFS picks it: 1 flight). A* finds Delhi → Hyderabad → Chennai, Rs 9,368.
Another: AirAsia has no direct Mumbai → Kolkata. BFS finds Mumbai → Bangalore → Kolkata (Rs 11,824);
A* finds Mumbai → Delhi → Kolkata (Rs 10,588).

**Likely questions:**
- *Difference between BFS and A\*?* BFS counts edges; A* adds up costs and uses a heuristic to
  search towards the goal.
- *What if h overestimated?* A* could skip the cheapest path and return a more expensive one.
- *Why not just Dijkstra/UCS?* A* is like UCS plus the heuristic, so it explores fewer paths.
  (Only answer if asked; UCS isn't part of our project.)
