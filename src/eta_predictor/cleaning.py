"""Load and clean raw AIS position reports.

Every step takes a DataFrame and returns a new one. Errors are raised, never
swallowed, so a failed step cannot pass off dirty data as clean.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from eta_predictor.config import Route
from eta_predictor.features import EXTRA_COLUMNS, EXTRAS
from eta_predictor.geo import KM_PER_NAUTICAL_MILE, haversine_km

logger = logging.getLogger(__name__)

TIME_COLUMNS = ["StartTime", "EndTime", "time"]
PORT_COLUMNS = ["StartLatitude", "StartLongitude", "EndLatitude", "EndLongitude"]
POSITION = ["Latitude", "Longitude"]
NUMERIC_COLUMNS = [*PORT_COLUMNS, *POSITION, "SOG", "COG", "TH"]
REQUIRED_COLUMNS = ["TripID", "ID", *TIME_COLUMNS, *NUMERIC_COLUMNS]

# Values that must not change during a trip.
TRIP_CONSTANTS = [
    "MMSI", "Name", "Callsign", "shiptype", "Length", "Breadth", "Draught",
    "StartPort", "EndPort", "StartTime", "EndTime", *PORT_COLUMNS,
]  # fmt: skip

# Largest valid value per signal. AIS sends SOG 102.3, COG 360 and heading 511
# to say "not available", so those must become missing values.
VALID_MAX = {"SOG": 102.2, "COG": 359.9, "TH": 359}


def load_ais_csv(path: str | Path) -> pd.DataFrame:
    """Read a raw AIS export and give every column its proper type."""
    df = pd.read_csv(path, quotechar="'", na_values=["?"], low_memory=False)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
    for column in TIME_COLUMNS:
        df[column] = pd.to_datetime(df[column], errors="coerce", format="ISO8601")
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    for column in df.columns.intersection(EXTRA_COLUMNS):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    # AIS sends 0 when the ship size is unknown.
    for column in df.columns.intersection(EXTRAS["ship size"]):
        df[column] = df[column].where(df[column] > 0)
    return df


def harmonise_trips(df: pd.DataFrame) -> pd.DataFrame:
    """Replace conflicting per-trip constants with the trip's most common value."""
    df = df.dropna(subset=["TripID", "ID"]).copy()
    trips = df["TripID"]
    for column in TRIP_CONSTANTS:
        if column not in df.columns:
            continue
        counts = df.groupby(["TripID", column]).size().reset_index(name="n")
        winners = counts.sort_values("n", ascending=False, kind="stable")
        winners = winners.drop_duplicates("TripID").set_index("TripID")[column]
        df[column] = trips.map(winners)
    return df


def drop_duplicate_reports(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first copy of every report within a trip."""
    return df.drop_duplicates(["TripID", "ID"])


def drop_invalid_times(df: pd.DataFrame) -> pd.DataFrame:
    """Keep reports that lie inside a trip of positive duration."""
    valid = (df["EndTime"] > df["StartTime"]) & df["time"].between(df["StartTime"], df["EndTime"])
    return df[valid]


def sort_reports(df: pd.DataFrame) -> pd.DataFrame:
    """Order reports chronologically within each trip."""
    return df.sort_values(["TripID", "time", "ID"], ignore_index=True)


def _interpolate(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Fill gaps linearly within each trip."""
    return df.groupby("TripID")[columns].transform(
        lambda values: values.interpolate(limit_direction="both")
    )


def mask_invalid_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Turn coordinates that do not exist on Earth into missing values."""
    df = df.copy()
    valid = df["Latitude"].between(-90, 90) & df["Longitude"].between(-180, 180)
    df.loc[~valid, POSITION] = np.nan
    return df


def find_position_spikes(
    df: pd.DataFrame, max_speed_knots: float = 40.0, tolerance_km: float = 3.0
) -> pd.Series:
    """Mark reports that the vessel could neither reach nor leave in time.

    Requiring both keeps correct reports after a reception gap. ``tolerance_km``
    absorbs rounded timestamps and coordinates.
    """
    previous = df.groupby("TripID")[[*POSITION, "time"]].shift()
    distance = haversine_km(
        previous["Latitude"], previous["Longitude"], df["Latitude"], df["Longitude"]
    )
    hours = (df["time"] - previous["time"]).dt.total_seconds() / 3600
    jump_in = distance > hours * max_speed_knots * KM_PER_NAUTICAL_MILE + tolerance_km
    jump_out = jump_in.groupby(df["TripID"]).shift(-1, fill_value=False)
    return jump_in & jump_out


def clean_positions(df: pd.DataFrame) -> pd.DataFrame:
    """Replace missing and impossible positions by interpolation."""
    df = mask_invalid_coordinates(df)
    df[POSITION] = _interpolate(df, POSITION)
    df.loc[find_position_spikes(df), POSITION] = np.nan
    df[POSITION] = _interpolate(df, POSITION)
    return df.dropna(subset=POSITION)


def mask_unavailable_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the AIS codes for "not available" into missing values."""
    df = df.copy()
    for column, maximum in VALID_MAX.items():
        df[column] = df[column].where(df[column].between(0, maximum))
    return df


def clean_speed(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing speeds; drop trips without any speed."""
    return df.assign(SOG=_interpolate(df, ["SOG"])["SOG"]).dropna(subset="SOG")


def interpolate_angle(df: pd.DataFrame, column: str) -> pd.Series:
    """Fill missing angles as unit vectors, so 359 and 1 average to 0, not 180."""
    radians = np.radians(df[column])
    parts = pd.DataFrame({"TripID": df["TripID"], "x": np.cos(radians), "y": np.sin(radians)})
    parts = _interpolate(parts, ["x", "y"])
    return df[column].fillna(np.degrees(np.arctan2(parts["y"], parts["x"])) % 360)


def clean_course(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing courses; drop trips without any course."""
    return df.assign(COG=interpolate_angle(df, "COG")).dropna(subset="COG")


def clean_heading(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing headings; without any heading, assume the course."""
    return df.assign(TH=interpolate_angle(df, "TH").fillna(df["COG"]))


def filter_route(df: pd.DataFrame, route: Route, radius_km: float = 20.0) -> pd.DataFrame:
    """Keep trips that start and end within ``radius_km`` of the route's ports."""
    from_start = haversine_km(df["StartLatitude"], df["StartLongitude"], *route.start)
    from_end = haversine_km(df["EndLatitude"], df["EndLongitude"], *route.end)
    return df[(from_start <= radius_km) & (from_end <= radius_km)]


def clean_trips(
    df: pd.DataFrame, route: Route | None = None, radius_km: float = 20.0
) -> pd.DataFrame:
    """Run the complete cleaning pipeline."""
    steps = [
        harmonise_trips,
        drop_duplicate_reports,
        drop_invalid_times,
        sort_reports,
        clean_positions,
        mask_unavailable_signals,
        clean_speed,
        clean_course,
        clean_heading,
    ]
    for step in steps:
        before = len(df)
        df = step(df)
        logger.info("%s: kept %d of %d reports", step.__name__, len(df), before)
    if route is not None:
        df = filter_route(df, route, radius_km)
        logger.info("filter_route: kept %d reports", len(df))
    if df.empty:
        raise ValueError("No reports left after cleaning. Check the route and radius.")
    return df.reset_index(drop=True)
