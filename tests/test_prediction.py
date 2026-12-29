import numpy as np
import pandas as pd
import pytest

from eta_predictor.cleaning import clean_trips
from eta_predictor.config import ROUTES
from eta_predictor.features import FEATURES, build_features
from eta_predictor.modeling import TrainedModel, error_ranges, train
from eta_predictor.prediction import Arrival, load_positions, predict_arrival, predict_file
from eta_predictor.synthetic import example_positions, generate_trips

NOW = pd.Timestamp("2024-01-01 12:00")


@pytest.fixture(scope="module")
def model(features, route):
    return train(features, ["ExtraTrees", "LinearRegression"], route=route)


class Recorder:
    """Stands in for an estimator and remembers its input."""

    def __init__(self, seconds):
        self.seconds = seconds

    def predict(self, x):
        self.row = dict(zip(FEATURES, x[0], strict=True))
        return np.full(len(x), self.seconds)


def fake_model(seconds, low=0, high=0):
    ranges = pd.DataFrame({"remaining": [0, 7200], "low": [0, 2 * low], "high": [0, 2 * high]})
    metrics = pd.DataFrame({"Model": ["fake"], "MAE_min": [1.0], "RMSE_min": [1.0]})
    return TrainedModel({"fake": Recorder(seconds)}, metrics, FEATURES, {}, {"fake": ranges})


def predict(model, route, **change):
    values = {"latitude": 54, "longitude": 8, "departure": NOW - pd.Timedelta(hours=2)}
    return predict_arrival(model, route, **(values | {"now": NOW, "speed": 10} | change))


def test_prediction_uses_the_training_features(route):
    model = fake_model(3600)
    predict(model, route, latitude=route.end[0], longitude=route.end[1])
    row = model.estimators["fake"].row
    assert row["DistanceFromEnd"] == pytest.approx(0)
    assert row["DistanceFromStart"] > 80
    assert row["TimeFromStart"] == 7200
    assert row["Mean_SOG"] == 10


def test_range_depends_on_remaining_time(route):
    arrival = predict(fake_model(3600, -480, 480), route)
    assert arrival.about == NOW + pd.Timedelta(hours=1)
    assert arrival.earliest == NOW + pd.Timedelta(minutes=52)
    assert arrival.latest == NOW + pd.Timedelta(minutes=68)


def test_every_trip_counts_once_in_the_range():
    trips = np.repeat(np.arange(20), [500] + [5] * 19)
    error = np.where(trips == 0, 5000.0, 60.0 * trips)
    predicted = np.tile(1000.0, len(trips))
    ranges = error_ranges(predicted, predicted + error, trips)
    assert 0 <= ranges["low"].iloc[0] <= 180
    assert 960 <= ranges["high"].iloc[0] < 5000


def test_arrival_is_never_in_the_past(route):
    arrival = predict(fake_model(-5, -900), route)
    assert arrival.earliest == arrival.about == NOW


def test_range_contains_most_arrivals_of_new_trips(route):
    def reports(seed, trips):
        return build_features(clean_trips(generate_trips(route, trips, seed, 10), route))

    model = train(reports(1, 60), ["ExtraTrees"], test_size=0.4)
    new = reports(2, 40)
    result = predict_file(model, route, new)
    inside = new["EndTime"].between(result["EarliestArrival"], result["LatestArrival"])
    assert 0.65 < inside.mean() < 0.95


def test_file_keeps_columns_and_adds_arrivals(model, route, tmp_path):
    path = tmp_path / "ships.csv"
    example_positions(route).to_csv(path, index=False)
    result = predict_file(model, route, load_positions(path))
    assert result["Name"].tolist() == ["SYNTHETIC 001", "SYNTHETIC 002", "SYNTHETIC 003"]
    assert (result["EarliestArrival"] <= result["Arrival"]).all()
    assert (result["Arrival"] <= result["LatestArrival"]).all()


def test_chosen_model_is_used(model, route):
    arrivals = {predict(model, route, name=name).about for name in model.estimators}
    assert len(arrivals) > 1


def test_extras_change_the_prediction(features, route):
    model = train(features, ["LinearRegression"], extras=["ship size"])
    small, large = (predict(model, route, extras={"Length": x}).about for x in (90, 250))
    assert small != large
    assert predict(model, route)  # missing extras fall back to typical values


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"latitude": 95}, "out of range"),
        ({"speed": -1}, "speed"),
        ({"departure": NOW + pd.Timedelta(hours=1)}, "departure"),
        ({"speed": None}, "missing"),
    ],
)
def test_invalid_input_is_explained(model, route, change, message):
    with pytest.raises(ValueError, match=message):
        predict(model, route, **change)


def test_error_names_the_row(model, route):
    ships = example_positions(route)
    ships.loc[1, "Latitude"] = 99
    with pytest.raises(ValueError, match="Row 2"):
        predict_file(model, route, ships)


def test_model_of_another_route_is_rejected(model):
    with pytest.raises(ValueError, match="trained for bremerhaven-hamburg"):
        predict(model, ROUTES["kiel-gdynia"])


def test_positions_file_needs_all_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Latitude,Longitude\n54,8\n")
    with pytest.raises(ValueError, match="StartTime"):
        load_positions(path)


def test_arrival_text():
    def at(text):
        return pd.Timestamp(text)

    same = Arrival(at("2024-01-01 20:05"), at("2024-01-01 19:40"), at("2024-01-01 20:25"))
    assert str(same) == "2024-01-01, between 19:40 and 20:25 (about: 20:05)"
    night = Arrival(at("2024-01-01 23:55"), at("2024-01-01 23:40"), at("2024-01-02 00:25"))
    assert "2024-01-02 00:25" in str(night)
