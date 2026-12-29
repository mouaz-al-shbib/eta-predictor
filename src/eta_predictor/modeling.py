"""Train, evaluate, store and use ETA models."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from eta_predictor.config import Route
from eta_predictor.features import FEATURES, TARGET, add_course_and_distance
from eta_predictor.geo import KM_PER_NAUTICAL_MILE, initial_bearing

logger = logging.getLogger(__name__)

STACK = "Stacking"
BASELINE = "Simple estimate (distance / speed)"
MODEL_NAMES = (
    "ExtraTrees",
    "RandomForest",
    "GradientBoosting",
    "AdaBoost",
    "LinearRegression",
)
DEFAULT_MODELS = ("ExtraTrees", "RandomForest")


def make_model(name: str, seed: int = 42):
    """Create an untrained model by name."""
    # min_samples_leaf keeps forests small on disk and less prone to overfitting.
    forest = {"n_estimators": 100, "min_samples_leaf": 5, "n_jobs": -1}
    factories = {
        "ExtraTrees": lambda: ExtraTreesRegressor(**forest, random_state=seed),
        "RandomForest": lambda: RandomForestRegressor(**forest, random_state=seed),
        "GradientBoosting": lambda: GradientBoostingRegressor(random_state=seed),
        "AdaBoost": lambda: AdaBoostRegressor(random_state=seed),
        "LinearRegression": LinearRegression,
    }
    if name not in factories:
        raise ValueError(f"Unknown model {name!r}. Choose from: {', '.join(MODEL_NAMES)}")
    return factories[name]()


@dataclass
class TrainedModel:
    """A fitted estimator together with how it was evaluated."""

    estimator: object
    name: str
    metrics: pd.DataFrame
    sklearn_version: str = sklearn.__version__

    @property
    def average_error(self) -> float:
        """Average error of this model on unseen trips, in minutes."""
        return float(self.metrics.set_index("Model").loc[self.name, "MAE_min"])

    def results_table(self) -> pd.DataFrame:
        """Metrics with readable column names, best model first."""
        return self.metrics.sort_values("MAE_min").rename(
            columns={"MAE_min": "Average error (min)", "RMSE_min": "Error with outliers (min)"}
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path: str | Path) -> TrainedModel:
        """Load a saved model. Only open files you trust: joblib can run code."""
        model = joblib.load(path)
        if not isinstance(model, TrainedModel):
            raise ValueError(f"{path} was not saved by eta-predictor")
        if model.sklearn_version != sklearn.__version__:
            logger.warning(
                "Model was trained with scikit-learn %s, but %s is installed",
                model.sklearn_version,
                sklearn.__version__,
            )
        return model


def split_by_trip(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Split into train and test so that no trip appears in both.

    Consecutive reports of one trip are almost identical. Splitting single rows at
    random would leak the answer into the test set and make errors look far too small.
    """
    if df["TripID"].nunique() < 2:
        raise ValueError("At least two trips are needed to train and test a model")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train, test = next(splitter.split(df, groups=df["TripID"]))
    return df.iloc[train], df.iloc[test]


def _score(name: str, actual, predicted) -> dict:
    return {
        "Model": name,
        "MAE_min": mean_absolute_error(actual, predicted) / 60,
        "RMSE_min": root_mean_squared_error(actual, predicted) / 60,
    }


def _baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Remaining straight-line distance at the typical training speed, in seconds."""
    speed_kmh = train["SOG"].median() * KM_PER_NAUTICAL_MILE
    return (test["DistanceFromEnd"] / max(speed_kmh, 0.1) * 3600).to_numpy()


def _xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return model inputs and the target."""
    return df[FEATURES].to_numpy(), df[TARGET].to_numpy()


def train_single(name: str, train_df: pd.DataFrame, seed: int = 42):
    """Train one model."""
    logger.info("Training %s on %d reports", name, len(train_df))
    return make_model(name, seed).fit(*_xy(train_df))


def train_stack(names: Sequence[str], train_df: pd.DataFrame, seed: int = 42):
    """Combine several models with a linear model on top."""
    logger.info("Training stacked model")
    folds = min(5, train_df["TripID"].nunique())
    if folds < 2:
        raise ValueError("Stacking needs at least two training trips")
    # Folds must respect trips too, otherwise the meta-model learns from leaked data.
    cv = list(GroupKFold(folds).split(train_df, groups=train_df["TripID"]))
    models = [(name, make_model(name, seed)) for name in names]
    return StackingRegressor(models, LinearRegression(), cv=cv).fit(*_xy(train_df))


def evaluate(estimators: dict, train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Compare the baseline and all estimators on the test trips."""
    x_test, y_test = _xy(test_df)
    scores = [_score(BASELINE, y_test, _baseline(train_df, test_df))]
    scores += [_score(name, y_test, model.predict(x_test)) for name, model in estimators.items()]
    return pd.DataFrame(scores)


def train(
    df: pd.DataFrame,
    models: Sequence[str] = DEFAULT_MODELS,
    test_size: float = 0.2,
    max_rows: int | None = None,
    seed: int = 42,
) -> TrainedModel:
    """Split, train and evaluate; two or more models are combined by stacking.

    ``max_rows`` limits the training rows, which saves time on large datasets.
    The test set is never reduced.
    """
    if not models:
        raise ValueError("Select at least one model")
    train_df, test_df = split_by_trip(df, test_size, seed)
    if max_rows and len(train_df) > max_rows:
        train_df = train_df.sample(max_rows, random_state=seed)

    estimators = {name: train_single(name, train_df, seed) for name in models}
    if len(models) > 1:
        estimators[STACK] = train_stack(models, train_df, seed)
    final = STACK if len(models) > 1 else models[0]
    return TrainedModel(estimators[final], final, evaluate(estimators, train_df, test_df))


def predict_remaining(
    model: TrainedModel,
    route: Route,
    latitude: float,
    longitude: float,
    departure: pd.Timestamp,
    now: pd.Timestamp,
    speed: float,
    course: float | None = None,
    mean_speed: float | None = None,
    direction_change: float = 0.0,
) -> pd.Timedelta:
    """Predict the remaining travel time for one vessel position.

    ``speed`` and ``mean_speed`` are in knots. Without a course, the vessel is assumed
    to head straight for its destination.
    """
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Latitude or longitude is out of range")
    if speed < 0:
        raise ValueError("Speed must not be negative")
    if now < departure:
        raise ValueError("Departure must not be later than the current time")
    if course is None:
        course = initial_bearing(latitude, longitude, *route.end)
    report = pd.DataFrame(
        {
            "Latitude": [latitude],
            "Longitude": [longitude],
            "SOG": [speed],
            "COG": [course],
            "DirectionChange": [direction_change],
            "Mean_SOG": [speed if mean_speed is None else mean_speed],
            "StartLatitude": route.start[0],
            "StartLongitude": route.start[1],
            "EndLatitude": route.end[0],
            "EndLongitude": route.end[1],
            "StartTime": [departure],
            "time": [now],
        }
    )
    features = add_course_and_distance(report)[FEATURES].to_numpy()
    seconds = max(0.0, float(model.estimator.predict(features)[0]))
    return pd.Timedelta(seconds=round(seconds))
