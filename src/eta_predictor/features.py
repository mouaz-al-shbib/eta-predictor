"""Turn cleaned reports into model features.

Features only use the current and earlier reports of a trip, because that is all
that is known when a prediction is made at sea.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eta_predictor.geo import angular_difference, haversine_km

TARGET = "TimeUntilEnd"  # seconds
FEATURES = [
    "Latitude",
    "Longitude",
    "SOG",
    "COG_sin",
    "COG_cos",
    "DirectionChange",
    "Mean_SOG",
    "DistanceFromStart",
    "DistanceFromEnd",
    "TimeFromStart",
]
SPEED_WINDOW = 5  # reports


def add_course_and_distance(df: pd.DataFrame) -> pd.DataFrame:
    """Add the features that depend on a single report only."""
    course = np.radians(df["COG"])
    here = df["Latitude"], df["Longitude"]
    return df.assign(
        COG_sin=np.sin(course),
        COG_cos=np.cos(course),
        DistanceFromStart=haversine_km(df["StartLatitude"], df["StartLongitude"], *here),
        DistanceFromEnd=haversine_km(df["EndLatitude"], df["EndLongitude"], *here),
        TimeFromStart=(df["time"] - df["StartTime"]).dt.total_seconds(),
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all features and the target to cleaned, sorted reports."""
    df = add_course_and_distance(df)
    trips = df.groupby("TripID")
    previous_course = trips["COG"].shift().fillna(df["COG"])
    df["DirectionChange"] = angular_difference(df["COG"], previous_course)
    df["Mean_SOG"] = trips["SOG"].transform(
        lambda speed: speed.rolling(SPEED_WINDOW, min_periods=1).mean()
    )
    df[TARGET] = (df["EndTime"] - df["time"]).dt.total_seconds()
    return df
