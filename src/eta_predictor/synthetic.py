"""Generate artificial AIS reports for demos and tests.

The vessels do not exist. The output mimics the raw format, including typical
defects: duplicates, position spikes and "not available" codes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eta_predictor.config import Route
from eta_predictor.features import EXTRA_COLUMNS
from eta_predictor.geo import KM_PER_NAUTICAL_MILE, haversine_km, initial_bearing

# Rough sea lanes between the ports.
WAYPOINTS = {
    "bremerhaven-hamburg": [(53.75, 8.20), (53.98, 8.25), (53.88, 8.85), (53.87, 9.15),
                            (53.83, 9.33), (53.75, 9.41), (53.65, 9.52),
                            (53.58, 9.63), (53.55, 9.75)],
    "kiel-gdynia": [(54.50, 10.30), (54.55, 11.20), (54.45, 12.10), (54.80, 13.30),
                    (54.90, 15.50), (54.90, 18.00), (54.65, 18.85)],
}  # fmt: skip


def generate_trips(
    route: Route, trips: int = 40, seed: int = 42, interval_minutes: int = 4
) -> pd.DataFrame:
    """Create raw reports for ``trips`` artificial voyages along ``route``.

    Routes without an entry in ``WAYPOINTS`` are sailed in a straight line.
    """
    rng = np.random.default_rng(seed)
    path = np.array([route.start, *WAYPOINTS.get(route.key, []), route.end])
    legs = haversine_km(path[:-1, 0], path[:-1, 1], path[1:, 0], path[1:, 1])
    milestones = np.concatenate([[0], np.cumsum(legs)])
    voyages = [_voyage(route, path, milestones, i, rng, interval_minutes) for i in range(trips)]
    df = pd.concat(voyages, ignore_index=True)
    df.insert(0, "ID", np.arange(1, len(df) + 1))
    return _add_defects(df, rng)


def _voyage(route, path, milestones, number, rng, interval) -> pd.DataFrame:
    length = rng.uniform(90, 250)
    wind = rng.uniform(2, 30)
    # Larger ships sail faster; strong wind slows every ship down.
    cruise = 9 + (length - 90) / 20 - wind / 12 + rng.normal(0, 0.8)
    distance, travelled, speeds = 0.0, [], []
    drift = 0.0
    while distance < milestones[-1]:
        drift = 0.9 * drift + rng.normal(0, 0.25)
        harbour = min(distance, milestones[-1] - distance) < 12
        speed = max(3.0, cruise * (0.55 if harbour else 1.0) + drift)
        travelled.append(distance)
        speeds.append(speed)
        distance += speed * KM_PER_NAUTICAL_MILE * interval / 60
    travelled.append(milestones[-1])
    speeds.append(3.0)

    latitude = np.interp(travelled, milestones, path[:, 0])
    longitude = np.interp(travelled, milestones, path[:, 1])
    course = initial_bearing(latitude[:-1], longitude[:-1], latitude[1:], longitude[1:])
    course = np.append(course, course[-1])
    n = len(travelled)
    start = pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=int(rng.integers(0, 500_000)))
    time = start + pd.to_timedelta(np.arange(n) * interval, unit="min")
    return pd.DataFrame(
        {
            "TripID": number + 1,
            "MMSI": 999_000_000 + number,
            "Name": f"SYNTHETIC {number + 1:03d}",
            "StartPort": route.origin.upper(),
            "EndPort": route.destination.upper(),
            "StartLatitude": route.start[0],
            "StartLongitude": route.start[1],
            "EndLatitude": route.end[0],
            "EndLongitude": route.end[1],
            "StartTime": time[0],
            "EndTime": time[-1],
            "time": time,
            "Latitude": (latitude + rng.normal(0, 0.002, n)).round(4),
            "Longitude": (longitude + rng.normal(0, 0.002, n)).round(4),
            "SOG": np.round(speeds, 1),
            "Length": round(length),
            "Breadth": round(length / 6.5),
            "Draught": round(length / 22, 1),
            "WindSpeed": np.clip(wind + rng.normal(0, 1, n), 0, None).round(1),
            "WaveHeight": np.clip(wind / 10 + rng.normal(0, 0.1, n), 0, None).round(1),
            "COG": ((course + rng.normal(0, 2, n)) % 360).round(1) % 360,
            "TH": (course + rng.normal(0, 3, n)).round() % 360,
        }
    )


def example_positions(route: Route, ships: int = 3) -> pd.DataFrame:
    """Create an example file for predicting several ships at once."""
    voyages = generate_trips(route, ships).drop_duplicates("ID").groupby("TripID")
    rows = [voyage.iloc[len(voyage) // 3] for _, voyage in voyages]
    columns = ["Name", "Latitude", "Longitude", "SOG", "COG", "StartTime", "time"]
    return pd.DataFrame(rows)[[*columns, *EXTRA_COLUMNS]].reset_index(drop=True)


def _add_defects(df: pd.DataFrame, rng) -> pd.DataFrame:
    def some(share):
        return rng.random(len(df)) < share

    df.loc[some(0.02), "TH"] = 511
    df.loc[some(0.01), "SOG"] = 102.3
    df.loc[some(0.01), "COG"] = 360.0
    df.loc[some(0.002), "Latitude"] += 2.0
    return pd.concat([df, df[some(0.02)]], ignore_index=True)
