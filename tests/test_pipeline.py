import numpy as np

from src.data_loader import load_data
from src.evaluate import evaluate_model
from src.features import engineer_features
from src.model import train_model


def test_full_pipeline_runs_end_to_end(tmp_path, monkeypatch, long_frame, capsys):
    """Same steps as main.py, on fake data instead of the Kaggle CSV."""
    monkeypatch.chdir(tmp_path)
    long_frame.to_csv("climate.csv")

    df = load_data("climate.csv")
    df = engineer_features(df, target_col="meantemp")
    model, X_test, y_test = train_model(df, target_col="meantemp")
    evaluate_model(model, X_test, y_test)

    output = capsys.readouterr().out
    assert "MAE" in output and "RMSE" in output
    assert np.isfinite(model.predict(X_test)).all()
    assert (tmp_path / "outputs" / "plots" / "forecast_plot.png").exists()
