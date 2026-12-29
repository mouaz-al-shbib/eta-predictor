import joblib
import pandas as pd
import pytest

from eta_predictor.features import FEATURES
from eta_predictor.modeling import (
    BASELINE,
    MODEL_NAMES,
    STACK,
    TrainedModel,
    make_model,
    predict_remaining,
    split_by_trip,
    train,
)

NOW = pd.Timestamp("2024-01-01 12:00")


@pytest.fixture(scope="module")
def model(features):
    return train(features, ["ExtraTrees", "LinearRegression"])


class Recorder:
    """Stands in for an estimator and remembers its input."""

    def predict(self, x):
        self.row = dict(zip(FEATURES, x[0], strict=True))
        return [-5.0]


def test_no_trip_is_in_both_train_and_test(features):
    train_df, test_df = split_by_trip(features)
    assert set(train_df["TripID"]).isdisjoint(test_df["TripID"])
    assert len(train_df) + len(test_df) == len(features)


def test_stack_beats_baseline(model):
    errors = model.metrics.set_index("Model")["MAE_min"]
    assert model.name == STACK
    assert errors[STACK] < errors[BASELINE]


def test_results_are_readable_and_sorted(model):
    table = model.results_table()
    assert "MAE_min" not in table.columns
    assert table["Average error (min)"].is_monotonic_increasing
    assert model.average_error == model.metrics.set_index("Model").loc[STACK, "MAE_min"]


def test_single_model_is_not_stacked(features):
    assert train(features, ["LinearRegression"], max_rows=50).name == "LinearRegression"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_can_be_created(name):
    assert hasattr(make_model(name), "fit")


def test_invalid_training_input(features):
    with pytest.raises(ValueError, match="Unknown model"):
        train(features, ["Oracle"])
    with pytest.raises(ValueError, match="at least one"):
        train(features, [])
    with pytest.raises(ValueError, match="two trips"):
        train(features[features["TripID"] == 1])


def test_saved_model_predicts_the_same(model, route, tmp_path):
    loaded = TrainedModel.load(model.save(tmp_path / "models" / "m.joblib"))
    args = (route, 53.98, 8.25, NOW - pd.Timedelta(hours=3), NOW, 12)
    assert predict_remaining(loaded, *args) == predict_remaining(model, *args)


def test_foreign_file_is_rejected(tmp_path):
    joblib.dump({"a": 1}, tmp_path / "x.joblib")
    with pytest.raises(ValueError, match="not saved by"):
        TrainedModel.load(tmp_path / "x.joblib")


def test_prediction_features_match_training(route):
    recorder = Recorder()
    model = TrainedModel(recorder, "fake", pd.DataFrame())
    remaining = predict_remaining(model, route, *route.end, NOW - pd.Timedelta(hours=2), NOW, 10)
    assert remaining == pd.Timedelta(0)  # never negative
    assert recorder.row["DistanceFromEnd"] == pytest.approx(0)
    assert recorder.row["DistanceFromStart"] > 80
    assert recorder.row["TimeFromStart"] == 7200
    assert recorder.row["Mean_SOG"] == 10


@pytest.mark.parametrize(
    "change", [{"latitude": 95}, {"speed": -1}, {"departure": NOW + pd.Timedelta(hours=1)}]
)
def test_invalid_prediction_input(route, change):
    values = {"latitude": 54, "longitude": 8, "departure": NOW, "now": NOW, "speed": 10}
    with pytest.raises(ValueError):
        predict_remaining(None, route, **(values | change))
