import matplotlib

matplotlib.use("Agg")  # draw plots without a display, so tests also work in CI

import numpy as np
import pandas as pd
import pytest

from src.features import engineer_features


@pytest.fixture
def daily_frame():
    """60 days of fake daily temperatures with a date index (raw, no features)."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2020-01-01", periods=60, freq="D", name="date")
    return pd.DataFrame({"meantemp": rng.normal(25, 5, size=60)}, index=index)


@pytest.fixture
def featured_frame(daily_frame):
    """The same 60 days after feature engineering."""
    return engineer_features(daily_frame.copy(), target_col="meantemp")


@pytest.fixture
def long_frame():
    """200 days of seasonal-looking temperatures (raw), enough to train a model."""
    rng = np.random.default_rng(1)
    index = pd.date_range("2019-01-01", periods=200, freq="D", name="date")
    seasonal = 20 + 8 * np.sin(np.arange(200) * 2 * np.pi / 365)
    return pd.DataFrame(
        {"meantemp": seasonal + rng.normal(0, 0.5, size=200)}, index=index
    )


@pytest.fixture
def long_featured_frame(long_frame):
    return engineer_features(long_frame.copy(), target_col="meantemp")
