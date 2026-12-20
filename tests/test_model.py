import numpy as np
import pytest

from src.model import train_model

TARGET = "meantemp"
FEATURES = [
    "lag_1", "lag_7",
    "rolling_mean_7", "rolling_std_7",
    "month", "day_of_week",
]


def test_model_uses_only_the_six_feature_columns(long_featured_frame):
    _, X_test, _ = train_model(long_featured_frame, TARGET)

    assert list(X_test.columns) == FEATURES
    assert TARGET not in X_test.columns


def test_split_is_chronological_and_about_80_20(long_featured_frame):
    df = long_featured_frame

    _, X_test, y_test = train_model(df, TARGET)

    n_test = len(X_test)
    assert n_test == pytest.approx(0.2 * len(df), abs=1)
    # The test set is exactly the most recent rows, in order. So training only
    # ever sees the past, and nothing is shuffled.
    assert X_test.index.equals(df.index[-n_test:])
    assert y_test.index.equals(X_test.index)


def test_model_is_a_fitted_forest_of_100_trees(long_featured_frame):
    model, X_test, _ = train_model(long_featured_frame, TARGET)

    predictions = model.predict(X_test)

    assert len(model.estimators_) == 100
    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all()


def test_training_is_reproducible(long_featured_frame):
    model_a, X_a, _ = train_model(long_featured_frame, TARGET)
    model_b, X_b, _ = train_model(long_featured_frame, TARGET)

    np.testing.assert_array_equal(model_a.predict(X_a), model_b.predict(X_b))
