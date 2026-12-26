# =============================================================
# FlyWise - Module C (part 2): Route search with BFS and A*
# Owner: M. Ahmed
# Graph:  each city is a node. There is an edge A -> B when the
#         chosen airline has a NON-STOP flight from A to B in the data.
# Cost:   each edge costs the PRICE our best model predicts for that
#         non-stop flight (same class, days left and departure time).
# BFS:    finds the route with the FEWEST flights (ignores price).
# A*:     finds the CHEAPEST route. f(n) = g(n) + h(n)
#         g(n) = price paid so far
#         h(n) = cheapest price-per-km of any edge x straight-line km to the goal
#         h never overestimates, so A* returns the cheapest route.
# Run:  py route_search.py
# =============================================================

import math
from collections import deque
import pandas as pd

from data_prep import load_clean_data, get_data, make_input_row
from rf_model import best_rf

# Latitude and longitude of each city (used only for the A* heuristic)
CITY_COORDS = {
    "Delhi": (28.61, 77.21),
    "Mumbai": (19.08, 72.88),
    "Bangalore": (12.97, 77.59),
    "Kolkata": (22.57, 88.36),
    "Hyderabad": (17.39, 78.49),
    "Chennai": (13.08, 80.27),
}


def distance_km(city_a, city_b):
    """Straight-line distance between two cities (haversine formula)."""
    lat1, lon1 = map(math.radians, CITY_COORDS[city_a])
    lat2, lon2 = map(math.radians, CITY_COORDS[city_b])
    a = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * math.asin(math.sqrt(a))          # 6371 km = radius of the Earth


def build_graph(df, airline, flight_class):
    """Graph as a dictionary: city -> list of cities it has a non-stop flight to."""
    nonstop = df[(df["airline"] == airline) & (df["class"] == flight_class) & (df["stops"] == 0)]
    graph = {city: [] for city in CITY_COORDS}
    for (src, dst), group in nonstop.groupby(["source_city", "destination_city"]):
        graph[src].append(dst)
    return graph, nonstop


def edge_costs(graph, nonstop, model, columns, airline, flight_class, days_left, departure_time):
    """Predict the price of every edge in the graph with the model."""
    durations = nonstop.groupby(["source_city", "destination_city"])["duration"].median()
    edges, rows = [], []
    for src in graph:
        for dst in graph[src]:
            edges.append((src, dst))
            rows.append(make_input_row(columns, src, dst, airline, flight_class,
                                       days_left, departure_time, 0, durations[(src, dst)]))
    if not rows:
        return {}
    prices = model.predict(pd.concat(rows))                 # one prediction per edge
    return {edge: float(price) for edge, price in zip(edges, prices)}


def bfs(graph, start, goal):
    """Breadth-first search: returns the path with the fewest flights, or None."""
    queue = deque([[start]])           # queue of paths, starting with just [start]
    visited = {start}
    while queue:
        path = queue.popleft()         # take the oldest path (FIFO)
        city = path[-1]
        if city == goal:
            return path
        for neighbour in graph[city]:
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(path + [neighbour])
    return None                        # goal can't be reached with this airline


def a_star(graph, costs, start, goal):
    """A* search: returns (cheapest path, its total price), or (None, None)."""
    # Cheapest price per km of any flight in this graph. Every flight costs at least
    # this much per km, so price_per_km x straight-line distance never overestimates.
    price_per_km = min(costs[(a, b)] / distance_km(a, b) for (a, b) in costs)

    def h(city):
        return price_per_km * distance_km(city, goal)

    open_list = [(h(start), 0, [start])]   # each item: (f, g, path)
    closed = set()
    while open_list:
        open_list.sort()                   # smallest f first
        f, g, path = open_list.pop(0)
        city = path[-1]
        if city == goal:
            return path, g
        if city in closed:
            continue
        closed.add(city)
        for neighbour in graph[city]:
            if neighbour not in closed:
                new_g = g + costs[(city, neighbour)]
                open_list.append((new_g + h(neighbour), new_g, path + [neighbour]))
    return None, None


def path_cost(path, costs):
    """Total predicted price of a path."""
    return sum(costs[(path[i], path[i + 1])] for i in range(len(path) - 1))


def plan_trip(df, model, columns, source, destination, airline,
              flight_class="Economy", days_left=15, departure_time="Morning"):
    """Run BFS and A* for one trip. Returns a dictionary with both results."""
    graph, nonstop = build_graph(df, airline, flight_class)
    costs = edge_costs(graph, nonstop, model, columns, airline, flight_class,
                       days_left, departure_time)
    result = {"graph": graph, "costs": costs, "bfs": None, "bfs_cost": None,
              "astar": None, "astar_cost": None, "direct_cost": costs.get((source, destination))}
    if not costs:
        return result
    result["bfs"] = bfs(graph, source, destination)
    if result["bfs"]:
        result["bfs_cost"] = path_cost(result["bfs"], costs)
    result["astar"], result["astar_cost"] = a_star(graph, costs, source, destination)
    return result


if __name__ == "__main__":
    print("Training the Random Forest that gives the edge prices...")
    X_train, X_val, X_test, y_train, y_val, y_test = get_data()
    model = best_rf().fit(X_train, y_train)
    df = load_clean_data()

    # Compare BFS and A* on 10 trips (Economy, 15 days left, morning)
    trips = [("Delhi", "Chennai", "AirAsia"), ("Mumbai", "Kolkata", "AirAsia"),
             ("Delhi", "Hyderabad", "Vistara"), ("Bangalore", "Kolkata", "Vistara"),
             ("Chennai", "Mumbai", "GO_FIRST"), ("Hyderabad", "Delhi", "GO_FIRST"),
             ("Kolkata", "Chennai", "SpiceJet"), ("Delhi", "Bangalore", "SpiceJet"),
             ("Mumbai", "Delhi", "Indigo"), ("Delhi", "Chennai", "Air_India")]
    rows = []
    for source, destination, airline in trips:
        r = plan_trip(df, model, X_train.columns, source, destination, airline)
        rows.append({
            "Trip": f"{source} -> {destination}", "Airline": airline,
            "Direct price": round(r["direct_cost"]) if r["direct_cost"] else "no direct",
            "BFS route": " -> ".join(r["bfs"]) if r["bfs"] else "-",
            "BFS price": round(r["bfs_cost"]) if r["bfs_cost"] else "-",
            "A* route": " -> ".join(r["astar"]) if r["astar"] else "-",
            "A* price": round(r["astar_cost"]) if r["astar_cost"] else "-",
        })
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    table.to_csv("charts/route_results.csv", index=False)
