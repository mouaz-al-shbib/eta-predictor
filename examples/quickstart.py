"""Clean data, train a model and predict an arrival, all from Python."""

import pandas as pd

from eta_predictor.cleaning import clean_trips
from eta_predictor.config import ROUTES
from eta_predictor.features import build_features
from eta_predictor.modeling import predict_remaining, train
from eta_predictor.synthetic import generate_trips

route = ROUTES["bremerhaven-hamburg"]

# Use cleaning.load_ais_csv("your_file.csv") here to work with real data.
raw = generate_trips(route, trips=15)
reports = build_features(clean_trips(raw, route))

model = train(reports, ["ExtraTrees"])
print(model.metrics.to_string(index=False, float_format="%.1f"))

now = pd.Timestamp("2024-01-01 11:00")
remaining = predict_remaining(
    model,
    route,
    latitude=53.98,
    longitude=8.25,
    departure=pd.Timestamp("2024-01-01 08:00"),
    now=now,
    speed=12,
)
print(f"Expected arrival: {now + remaining}")
