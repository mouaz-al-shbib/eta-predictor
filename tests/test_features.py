import pytest

from eta_predictor.features import FEATURES, TARGET, build_features


def test_features_are_complete(features):
    assert not features[[*FEATURES, TARGET]].isna().any().any()


def test_trip_starts_and_ends_at_the_ports(features):
    trip = features[features["TripID"] == features["TripID"].iloc[0]]
    first, last = trip.iloc[0], trip.iloc[-1]
    assert first["DistanceFromStart"] < 2
    assert first["DirectionChange"] == 0
    assert last["DistanceFromEnd"] < 2
    assert last[TARGET] == 0


def test_features_do_not_use_later_reports(features):
    """Cutting off the rest of a trip must not change the features so far."""
    trip = features[features["TripID"] == features["TripID"].iloc[0]]
    partial = build_features(trip.iloc[:10])
    assert partial[FEATURES].to_numpy() == pytest.approx(trip.iloc[:10][FEATURES].to_numpy())
