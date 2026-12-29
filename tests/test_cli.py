from eta_predictor.cli import main
from eta_predictor.maps import position_map, trip_map


def test_full_workflow(tmp_path, capsys):
    raw, clean, model = (str(tmp_path / name) for name in ("raw.csv", "clean.csv", "m.joblib"))
    assert main(["demo-data", raw, "--trips", "6"]) == 0
    assert main(["clean", raw, clean]) == 0
    assert main(["train", raw, model, "--models", "LinearRegression"]) == 0
    position = ["--lat", "53.98", "--lon", "8.25", "--speed", "12"]
    times = ["--departure", "2024-01-01 08:00", "--time", "2024-01-01 11:00"]
    assert main(["predict", model, *position, *times]) == 0
    assert "Arrival:   2024-01-01" in capsys.readouterr().out


def test_errors_are_short_and_set_the_exit_code(tmp_path, capsys):
    assert main(["clean", str(tmp_path / "none.csv"), "out.csv"]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_maps_show_ports_and_position(features, route):
    trip = features[features["TripID"] == 1]
    assert "Hamburg" in trip_map(trip, route).get_root().render()
    assert "Current position" in position_map(54, 8.2, route).get_root().render()


def test_map_is_zoomed_to_a_position_outside_the_ports(route):
    south_west, north_east = position_map(54.2, 7.9, route).get_bounds()
    html = position_map(54.2, 7.9, route).get_root().render()
    assert "fitBounds" in html
    assert south_west[1] == 7.9
    assert north_east[0] == 54.2
