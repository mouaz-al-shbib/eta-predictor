import joblib
import pytest

from eta_predictor.features import EXTRA_COLUMNS, FEATURES
from eta_predictor.modeling import (
    BASELINE,
    MODEL_NAMES,
    STACK,
    TrainedModel,
    make_model,
    split_by_trip,
    train,
)


@pytest.fixture(scope="module")
def model(features):
    return train(features, ["ExtraTrees", "LinearRegression"])


def test_no_trip_is_in_both_train_and_test(features):
    train_df, test_df = split_by_trip(features)
    assert set(train_df["TripID"]).isdisjoint(test_df["TripID"])
    assert len(train_df) + len(test_df) == len(features)


def test_stack_beats_baseline(model):
    errors = model.metrics.set_index("Model")["MAE_min"]
    assert set(model.estimators) == {"ExtraTrees", "LinearRegression", STACK}
    assert errors[STACK] < errors[BASELINE]


def test_best_model_has_the_lowest_error(model):
    assert model.average_error(model.best) == min(map(model.average_error, model.estimators))


def test_results_are_readable_and_sorted(model):
    table = model.results_table()
    assert "MAE_min" not in table.columns
    assert table["Average error (min)"].is_monotonic_increasing


def test_single_model_is_not_stacked(features):
    model = train(features, ["LinearRegression"], max_rows=50)
    assert list(model.estimators) == ["LinearRegression"]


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


def test_saved_model_is_unchanged(model, features, tmp_path):
    loaded = TrainedModel.load(model.save(tmp_path / "models" / "m.joblib"))
    x = features[FEATURES].to_numpy()
    assert loaded.best == model.best
    assert loaded.estimators[STACK].predict(x) == pytest.approx(model.estimators[STACK].predict(x))


def test_foreign_and_outdated_files_are_rejected(tmp_path):
    path = tmp_path / "x.joblib"
    joblib.dump({"a": 1}, path)
    with pytest.raises(ValueError, match="not saved by"):
        TrainedModel.load(path)
    joblib.dump(TrainedModel.__new__(TrainedModel), path)
    with pytest.raises(ValueError, match="train again"):
        TrainedModel.load(path)


def test_extras_are_used_only_on_request(features):
    plain = train(features, ["LinearRegression"])
    extra = train(features, ["LinearRegression"], extras=["ship size", "weather"])
    assert plain.features == FEATURES
    assert set(extra.features) - set(FEATURES) == set(EXTRA_COLUMNS)


def test_unavailable_extras_are_rejected(features):
    with pytest.raises(ValueError, match="no weather"):
        train(features.drop(columns="WindSpeed"), ["LinearRegression"], extras=["weather"])


def test_missing_ship_size_is_filled(features):
    df = features.copy()
    df.loc[df["TripID"] <= 3, "Length"] = float("nan")
    model = train(df, ["LinearRegression"], extras=["ship size"])
    assert model.average_error("LinearRegression") < 500
