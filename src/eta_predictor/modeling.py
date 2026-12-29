"""Train, evaluate, store and use ETA models."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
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
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict

from eta_predictor.config import Route
from eta_predictor.features import EXTRAS, FEATURES, TARGET, available_extras
from eta_predictor.geo import KM_PER_NAUTICAL_MILE

logger = logging.getLogger(__name__)

STACK = "Stacking"
RANGE = 0.8  # intended share of arrivals in the range; expect slightly fewer in practice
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
    """All fitted estimators together with how they performed on unseen trips."""

    estimators: dict[str, object]
    metrics: pd.DataFrame
    features: list[str]
    defaults: dict[str, float]  # used when an optional input is missing
    ranges: dict[str, pd.DataFrame]  # see error_ranges
    route: str | None = None
    sklearn_version: str = field(default=sklearn.__version__)

    @property
    def best(self) -> str:
        """Name of the model with the lowest average error."""
        return min(self.estimators, key=self.average_error)

    def average_error(self, name: str) -> float:
        """Average error on unseen trips, in minutes."""
        return float(self.metrics.set_index("Model").loc[name, "MAE_min"])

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
        if "estimators" not in vars(model):
            raise ValueError(f"{path} was saved by an older version. Please train again.")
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


def train_single(name: str, x: np.ndarray, y: np.ndarray, seed: int = 42):
    """Train one model."""
    logger.info("Training %s on %d reports", name, len(x))
    return make_model(name, seed).fit(x, y)


@dataclass
class StackedModel:
    """Several fitted models whose predictions are combined by a linear model."""

    models: list
    combiner: LinearRegression

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.combiner.predict(np.column_stack([model.predict(x) for model in self.models]))


def predict_unseen(name: str, x: np.ndarray, y: np.ndarray, trips, seed: int = 42) -> np.ndarray:
    """Predict every training trip with a model that was trained without that trip."""
    logger.info("Cross-validating %s", name)
    folds = GroupKFold(min(5, len(np.unique(trips))))
    return cross_val_predict(make_model(name, seed), x, y, groups=trips, cv=folds)


def error_ranges(predicted: np.ndarray, actual: np.ndarray, trips: np.ndarray) -> pd.DataFrame:
    """Return the usual error range for short to long remaining times, in seconds.

    For each remaining time, every trip counts once with its closest report. Reports of
    one trip share the same error, so counting them all would make ranges too narrow.
    """
    df = pd.DataFrame({"trip": trips, "error": actual - predicted, "predicted": predicted})
    count = df["trip"].nunique()
    # With few trips the outermost ones must be included to reach the intended share.
    tail = max(0.0, np.floor((count + 1) * (1 - RANGE) / 2) - 1) / max(count - 1, 1)
    rows = []
    for remaining in np.unique(np.quantile(predicted, np.linspace(0, 1, 25))):
        distance = (df["predicted"] - remaining).abs()
        closest = df.loc[distance.groupby(df["trip"]).idxmin(), "error"]
        rows.append((remaining, closest.quantile(tail), closest.quantile(1 - tail)))
    return pd.DataFrame(rows, columns=["remaining", "low", "high"])


def select_features(df: pd.DataFrame, extras: Sequence[str]) -> list[str]:
    """Return the standard features plus the requested optional ones."""
    features = list(FEATURES)
    for extra in extras:
        if extra not in available_extras(df):
            raise ValueError(f"The data has no {extra}: needs {', '.join(EXTRAS[extra])}")
        features += EXTRAS[extra]
    return features


def train(
    df: pd.DataFrame,
    models: Sequence[str] = DEFAULT_MODELS,
    extras: Sequence[str] = (),
    route: Route | None = None,
    test_size: float = 0.2,
    max_rows: int | None = None,
    seed: int = 42,
) -> TrainedModel:
    """Split, train and evaluate; two or more models are also combined by stacking.

    ``extras`` adds optional inputs, see ``features.EXTRAS``. ``max_rows`` limits the
    training rows, which saves time on large datasets. The test set is never reduced.
    """
    if not models:
        raise ValueError("Select at least one model")
    features = select_features(df, extras)
    train_df, test_df = split_by_trip(df, test_size, seed)
    if max_rows and len(train_df) > max_rows:
        train_df = train_df.sample(max_rows, random_state=seed)
    defaults = train_df[features].median()
    x_train = train_df[features].fillna(defaults).to_numpy()
    x_test = test_df[features].fillna(defaults).to_numpy()
    y_train, y_test = train_df[TARGET].to_numpy(), test_df[TARGET].to_numpy()

    trips = train_df["TripID"].to_numpy()
    if len(np.unique(trips)) < 2:
        raise ValueError("At least three trips are needed to train and test a model")

    estimators = {name: train_single(name, x_train, y_train, seed) for name in models}
    unseen = {name: predict_unseen(name, x_train, y_train, trips, seed) for name in models}
    if len(models) > 1:
        # The combiner must learn from unseen trips, otherwise it trusts overfitted models.
        inputs = np.column_stack(list(unseen.values()))
        combiner = LinearRegression().fit(inputs, y_train)
        estimators[STACK] = StackedModel(list(estimators.values()), combiner)
        unseen[STACK] = combiner.predict(inputs)

    scores = [_score(BASELINE, y_test, _baseline(train_df, test_df))]
    ranges = {}
    for name, estimator in estimators.items():
        predicted = estimator.predict(x_test)
        scores.append(_score(name, y_test, predicted))
        ranges[name] = error_ranges(
            np.concatenate([unseen[name], predicted]),
            np.concatenate([y_train, y_test]),
            np.concatenate([trips, test_df["TripID"]]),
        )
    return TrainedModel(
        estimators=estimators,
        metrics=pd.DataFrame(scores),
        features=features,
        defaults=defaults.to_dict(),
        ranges=ranges,
        route=route.key if route else None,
    )
