import numpy as np
import pandas as pd
import pytest

from eta_predictor import cleaning
from eta_predictor.config import ROUTES


def reports(n=5, **columns):
    """One trip heading north at about 10 knots, one report every 10 minutes."""
    time = pd.date_range("2024-01-01", periods=n, freq="10min")
    data = {
        "TripID": 1,
        "ID": np.arange(n),
        "StartTime": time[0],
        "EndTime": time[-1],
        "time": time,
        "Latitude": 54 + np.arange(n) * 0.028,
        "Longitude": 8.0,
        "SOG": 10.0,
        "COG": 0.0,
        "TH": 0.0,
    }
    return pd.DataFrame(data | columns)


def test_load_parses_quoted_dates_and_placeholders(tmp_path, raw):
    path = tmp_path / "raw.csv"
    sample = raw.head(3).astype({"SOG": object})
    sample.loc[1, "SOG"] = "?"
    sample["time"] = "'2024-01-01 08:06'"
    sample.to_csv(path, index=False, quoting=3)
    df = cleaning.load_ais_csv(path)
    assert (df["time"] == pd.Timestamp("2024-01-01 08:06")).all()
    assert np.isnan(df.loc[1, "SOG"])


def test_load_names_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("TripID,ID\n1,1\n")
    with pytest.raises(ValueError, match="Latitude"):
        cleaning.load_ais_csv(path)


def test_harmonise_uses_most_common_value_per_trip():
    df = reports(3, StartPort=["KIEL", "KIEL", "KIEL?"])
    assert cleaning.harmonise_trips(df)["StartPort"].tolist() == ["KIEL"] * 3


def test_duplicates_and_invalid_times_are_dropped():
    df = reports(3, ID=[1, 1, 2])
    assert len(cleaning.drop_duplicate_reports(df)) == 2
    df = reports(3)
    df.loc[2, "time"] += pd.Timedelta(days=1)
    assert len(cleaning.drop_invalid_times(df)) == 2


@pytest.mark.parametrize("wrong", [57.0, 91.0])
def test_wrong_position_is_interpolated(wrong):
    df = reports()
    expected = df["Latitude"].copy()
    df.loc[2, "Latitude"] = wrong
    assert cleaning.clean_positions(df)["Latitude"].tolist() == pytest.approx(expected.tolist())


def test_only_the_spike_is_marked():
    df = reports()
    df.loc[2, "Latitude"] = 57.0
    assert cleaning.find_position_spikes(df).tolist() == [False, False, True, False, False]


def test_correct_position_after_reception_gap_is_kept():
    df = reports()
    df.loc[3:, "Latitude"] += 1
    df.loc[3:, "time"] += pd.Timedelta(hours=6)
    pd.testing.assert_series_equal(cleaning.clean_positions(df)["Latitude"], df["Latitude"])


def test_unavailable_codes_are_interpolated_around_north():
    df = reports(3, SOG=[10, 102.3, 12], COG=[358, 360, 2], TH=[358, 511, 4])
    df = cleaning.mask_unavailable_signals(df)
    assert df.loc[1, ["SOG", "COG", "TH"]].isna().all()
    row = cleaning.clean_heading(cleaning.clean_course(cleaning.clean_speed(df))).iloc[1]
    assert row["SOG"] == pytest.approx(11)
    assert min(row["COG"], 360 - row["COG"]) == pytest.approx(0, abs=1e-6)
    assert row["TH"] == pytest.approx(1)


def test_missing_heading_falls_back_to_course():
    df = reports(3, COG=90.0, TH=np.nan)
    assert (cleaning.clean_heading(df)["TH"] == 90).all()


def test_speeds_are_not_mixed_between_trips():
    df = pd.concat([reports(2, SOG=5.0), reports(2, TripID=2, SOG=[np.nan, 15.0])])
    assert cleaning.clean_speed(df.reset_index(drop=True))["SOG"].tolist() == [5, 5, 15, 15]


def test_pipeline_removes_all_defects(raw, route):
    df = cleaning.clean_trips(raw, route)
    assert not df.duplicated(["TripID", "ID"]).any()
    assert not df[cleaning.NUMERIC_COLUMNS].isna().any().any()
    assert df["SOG"].max() < 30
    assert df["Latitude"].max() < 54.5


def test_pipeline_rejects_wrong_route(raw):
    with pytest.raises(ValueError, match="No reports left"):
        cleaning.clean_trips(raw, ROUTES["kiel-gdynia"])
