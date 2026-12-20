import numpy as np
import pandas as pd

from src.evaluate import evaluate_model


class FakeModel:
    """Stands in for a trained model that always returns the same predictions."""

    def __init__(self, predictions):
        self._predictions = np.array(predictions)

    def predict(self, X):
        return self._predictions


def test_evaluate_model_reports_correct_mae_and_rmse(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # so the plot is saved in a throwaway folder
    y_test = pd.Series([10.0, 20.0, 30.0])
    model = FakeModel([11.0, 18.0, 33.0])  # errors of 1, 2 and 3

    evaluate_model(model, None, y_test)

    output = capsys.readouterr().out
    assert "MAE:  2.00" in output   # (1 + 2 + 3) / 3
    assert "RMSE: 2.16" in output   # sqrt((1 + 4 + 9) / 3)


def test_evaluate_model_saves_the_forecast_plot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    y_test = pd.Series([10.0, 20.0, 30.0])

    evaluate_model(FakeModel([10.0, 20.0, 30.0]), None, y_test)

    assert (tmp_path / "outputs" / "plots" / "forecast_plot.png").exists()
