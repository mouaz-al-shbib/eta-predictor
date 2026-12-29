import pandas as pd

from eta_predictor.cli import main
from eta_predictor.maps import position_map, trip_map


def test_full_workflow(tmp_path, capsys):
    raw, clean, model, ships, result = (
        str(tmp_path / name)
        for name in ("raw.csv", "clean.csv", "m.joblib", "ships.csv", "result.csv")
    )
    assert main(["demo-data", raw, "--trips", "6"]) == 0
    assert main(["clean", raw, clean]) == 0
    options = ["--models", "LinearRegression", "--extras", "weather"]
    assert main(["train", raw, model, *options]) == 0
    position = ["--lat", "53.98", "--lon", "8.25", "--speed", "12", "--windspeed", "20"]
    times = ["--departure", "2024-01-01 08:00", "--time", "2024-01-01 11:00"]
    assert main(["predict", model, *position, *times]) == 0
    assert "(about: " in capsys.readouterr().out
    assert main(["example-positions", ships]) == 0
    assert main(["predict-file", model, ships, result]) == 0
    assert "LatestArrival" in pd.read_csv(result)


def test_errors_are_short_and_set_the_exit_code(tmp_path, capsys):
    assert main(["clean", str(tmp_path / "none.csv"), "out.csv"]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_maps_show_ports_and_position(features, route):
    trip = features[features["TripID"] == 1]
    assert "Hamburg" in trip_map(trip, route).get_root().render()
    assert "Current position" in position_map(54, 8.2, route).get_root().render()


def test_map_is_zoomed_to_a_position_outside_the_ports(route):
    html = "".join(position_map(54.2, 7.9, route).get_root().render().split())
    assert "fitBounds([[53.507097,7.9],[54.2,9.967923]]" in html
