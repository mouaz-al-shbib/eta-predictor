"""Predict arrival times, as a range and as a single best guess."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eta_predictor.config import Route
from eta_predictor.features import EXTRA_COLUMNS, add_course_and_distance
from eta_predictor.geo import initial_bearing
from eta_predictor.modeling import TrainedModel

REQUIRED = ["Latitude", "Longitude", "SOG", "StartTime", "time"]


@dataclass(frozen=True)
class Arrival:
    """Predicted arrival of one ship."""

    about: pd.Timestamp
    earliest: pd.Timestamp
    latest: pd.Timestamp

    def __str__(self) -> str:
        if self.earliest.date() == self.latest.date():
            return (
                f"{self.earliest:%Y-%m-%d}, between {self.earliest:%H:%M} and "
                f"{self.latest:%H:%M} (about: {self.about:%H:%M})"
            )
        style = "%Y-%m-%d %H:%M"
        return (
            f"between {self.earliest:{style}} and {self.latest:{style}} (about: {self.about:%H:%M})"
        )


def load_positions(path) -> pd.DataFrame:
    """Read a CSV file with the current position of one or more ships."""
    df = pd.read_csv(path)
    missing = [column for column in REQUIRED if column not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
    for column in ("StartTime", "time"):
        df[column] = pd.to_datetime(df[column], errors="coerce", format="ISO8601")
    for column in df.columns.intersection(["Latitude", "Longitude", "SOG", "COG", *EXTRA_COLUMNS]):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def _check(df: pd.DataFrame) -> None:
    """Reject positions that cannot be predicted and say which ones."""
    if df.empty:
        raise ValueError("There are no positions to predict")
    problems = {
        "a required value is missing": df[REQUIRED].isna().any(axis=1),
        "the position is out of range": ~(
            df["Latitude"].between(-90, 90) & df["Longitude"].between(-180, 180)
        ),
        "the speed is not between 0 and 102 knots": ~df["SOG"].between(0, 102.2),
        "the departure is later than the position": df["StartTime"] > df["time"],
    }
    for problem, rows in problems.items():
        if rows.any():
            where = f"Row {int(np.argmax(rows)) + 1}: " if len(df) > 1 else ""
            raise ValueError(where + problem)


def predict_file(
    model: TrainedModel, route: Route, positions: pd.DataFrame, name: str | None = None
) -> pd.DataFrame:
    """Add the predicted arrival to every ship position.

    Needs the columns in ``REQUIRED``. Without a course (``COG``), a ship is assumed to
    head straight for its destination. ``name`` selects a model; default is the best one.
    """
    if model.route not in (None, route.key):
        raise ValueError(f"This model was trained for {model.route}, not for {route.key}")
    _check(positions)
    name = name or model.best
    df = positions.assign(
        StartLatitude=route.start[0],
        StartLongitude=route.start[1],
        EndLatitude=route.end[0],
        EndLongitude=route.end[1],
    )
    direct = initial_bearing(df["Latitude"], df["Longitude"], *route.end)
    course = df["COG"].where(df["COG"].between(0, 359.9)) if "COG" in df else np.nan
    df["COG"] = pd.Series(course, index=df.index, dtype=float).fillna(direct)
    df = add_course_and_distance(df).assign(DirectionChange=0.0, Mean_SOG=df["SOG"])
    inputs = df.reindex(columns=model.features).fillna(model.defaults)
    seconds = np.clip(model.estimators[name].predict(inputs.to_numpy()), 0, None)

    ranges = model.ranges[name]
    low = seconds + np.interp(seconds, ranges["remaining"], ranges["low"])
    high = seconds + np.interp(seconds, ranges["remaining"], ranges["high"])
    low, high = np.clip(low, 0, seconds), np.maximum(high, seconds)

    def moment(offset):
        return (positions["time"] + pd.to_timedelta(offset, unit="s")).dt.round("min")

    return positions.assign(
        EarliestArrival=moment(low), Arrival=moment(seconds), LatestArrival=moment(high)
    )


def predict_arrival(
    model: TrainedModel,
    route: Route,
    latitude: float,
    longitude: float,
    departure: pd.Timestamp,
    now: pd.Timestamp,
    speed: float,
    course: float | None = None,
    extras: dict[str, float] | None = None,
    name: str | None = None,
) -> Arrival:
    """Predict the arrival of one ship. ``speed`` is in knots."""
    position = {
        "Latitude": latitude,
        "Longitude": longitude,
        "SOG": speed,
        "StartTime": departure,
        "time": now,
        **({} if course is None else {"COG": course}),
        **(extras or {}),
    }
    row = predict_file(model, route, pd.DataFrame([position]), name).iloc[0]
    return Arrival(row["Arrival"], row["EarliestArrival"], row["LatestArrival"])
