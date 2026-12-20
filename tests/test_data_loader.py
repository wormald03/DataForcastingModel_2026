import pandas as pd

from src.data_loader import load_data


def test_load_data_sorts_by_date_and_drops_missing_rows(tmp_path):
    csv = tmp_path / "climate.csv"
    csv.write_text(
        "date,meantemp\n"
        "2020-01-03,12.0\n"
        "2020-01-01,10.0\n"
        "2020-01-02,\n"  # missing value, should be dropped
        "2020-01-04,14.0\n"
    )

    df = load_data(csv)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "date"
    assert df.index.is_monotonic_increasing
    assert list(df["meantemp"]) == [10.0, 12.0, 14.0]
