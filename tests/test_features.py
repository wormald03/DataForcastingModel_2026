import numpy as np
import pandas as pd
import pytest

from src.features import engineer_features

TARGET = "meantemp"
FEATURES = [
    "lag_1", "lag_7",
    "rolling_mean_7", "rolling_std_7",
    "month", "day_of_week",
]


def test_all_feature_columns_are_created(featured_frame):
    for column in FEATURES:
        assert column in featured_frame.columns


def test_rows_without_enough_history_are_dropped(daily_frame, featured_frame):
    assert len(featured_frame) == len(daily_frame) - 7
    assert featured_frame[FEATURES].isna().sum().sum() == 0


def test_lag_features_use_values_from_earlier_days(daily_frame, featured_frame):
    original = daily_frame[TARGET]

    np.testing.assert_allclose(
        featured_frame["lag_1"], original.shift(1).loc[featured_frame.index]
    )
    np.testing.assert_allclose(
        featured_frame["lag_7"], original.shift(7).loc[featured_frame.index]
    )


def test_rolling_features_summarise_the_previous_seven_days(daily_frame, featured_frame):
    """The rolling mean and std for a date should cover the 7 days BEFORE it."""
    temps = daily_frame[TARGET]
    date = featured_frame.index[5]
    position = temps.index.get_loc(date)
    previous_week = temps.iloc[position - 7 : position]

    assert featured_frame.loc[date, "rolling_mean_7"] == pytest.approx(previous_week.mean())
    assert featured_frame.loc[date, "rolling_std_7"] == pytest.approx(previous_week.std())


def test_calendar_features_match_the_date(featured_frame):
    saturday = pd.Timestamp("2020-02-01")  # a Saturday in February

    assert featured_frame.loc[saturday, "month"] == 2
    assert featured_frame.loc[saturday, "day_of_week"] == 5
    assert featured_frame["month"].between(1, 12).all()
    assert featured_frame["day_of_week"].between(0, 6).all()


@pytest.mark.parametrize("feature", FEATURES)
def test_features_never_use_the_value_they_are_predicting(daily_frame, feature):
    """Data leakage check.

    Change the temperature on one day. Every feature for THAT day must stay the
    same, because the model is meant to predict that temperature, so it must
    not be able to see it (not even inside a rolling average).
    """
    changed_date = daily_frame.index[30]
    altered = daily_frame.copy()
    altered.loc[changed_date, TARGET] += 100

    before = engineer_features(daily_frame.copy(), TARGET)
    after = engineer_features(altered, TARGET)

    assert after.loc[changed_date, feature] == pytest.approx(
        before.loc[changed_date, feature]
    )
