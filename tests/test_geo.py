import numpy as np
import pytest

from eta_predictor.geo import angular_difference, haversine_km, initial_bearing


def test_one_degree_of_latitude_is_about_111_km():
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.195, abs=0.01)


def test_haversine_is_vectorised():
    result = haversine_km(np.zeros(2), np.zeros(2), np.array([0, 1]), np.zeros(2))
    assert result == pytest.approx([0, 111.195], abs=0.01)


@pytest.mark.parametrize(
    ("target", "bearing"), [((1, 0), 0), ((0, 1), 90), ((-1, 0), 180), ((0, -1), 270)]
)
def test_bearing_of_cardinal_directions(target, bearing):
    assert initial_bearing(0, 0, *target) == pytest.approx(bearing)


@pytest.mark.parametrize(("a", "b", "expected"), [(359, 1, 2), (1, 359, 2), (0, 180, 180)])
def test_angular_difference_wraps(a, b, expected):
    assert angular_difference(a, b) == pytest.approx(expected)
