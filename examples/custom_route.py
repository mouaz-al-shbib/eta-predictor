"""Use the pipeline for a route that is not built in, and save a trip map."""

import tempfile
from pathlib import Path

from eta_predictor.cleaning import clean_trips
from eta_predictor.config import Route
from eta_predictor.features import build_features
from eta_predictor.maps import trip_map
from eta_predictor.modeling import train
from eta_predictor.synthetic import generate_trips

route = Route(
    key="rostock-trelleborg",
    origin="Rostock",
    destination="Trelleborg",
    start=(54.18, 12.09),
    end=(55.37, 13.15),
)

reports = build_features(clean_trips(generate_trips(route, trips=15), route, radius_km=10))
model = train(reports, ["LinearRegression"], extras=["ship size"], route=route)
print(model.results_table().to_string(index=False, float_format="%.1f"))

path = Path(tempfile.gettempdir()) / "eta-predictor-trip.html"
trip_map(reports[reports["TripID"] == 1], route).save(str(path))
print(f"Open {path} in a browser to see the first trip")
