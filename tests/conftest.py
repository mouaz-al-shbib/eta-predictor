import pytest

from eta_predictor.cleaning import clean_trips
from eta_predictor.config import ROUTES
from eta_predictor.features import build_features
from eta_predictor.synthetic import generate_trips


@pytest.fixture(scope="session")
def route():
    return ROUTES["bremerhaven-hamburg"]


@pytest.fixture(scope="session")
def raw(route):
    return generate_trips(route, trips=12, interval_minutes=10)


@pytest.fixture(scope="session")
def features(raw, route):
    return build_features(clean_trips(raw, route))
