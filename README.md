# Time Series Forecaster

![CI](https://github.com/wormald03/DataForcastingModel_2026/actions/workflows/ci.yml/badge.svg)

A machine learning project that forecasts daily temperatures using a Random Forest Regressor, built in Python with a modular pipeline and an interactive Streamlit web app.

**[Try the live demo here](https://dataforcastingmodel2026-ewormald.streamlit.app/)**

---

## Project Overview

This project demonstrates a complete end-to-end machine learning forecasting pipeline, from raw data ingestion through to model evaluation, visualisation, and a deployed interactive web application. The model is trained on the Delhi Daily Climate dataset and predicts the next day's mean temperature using engineered lag features, rolling statistics, and calendar-based signals.

The project is structured with clean separation of concerns across multiple modules, making it easy to swap datasets, features, or models independently.

---

## Features

- Modular pipeline split across dedicated source files
- Feature engineering with lag values, rolling statistics, and calendar signals
- Chronological train/test split with checks against data leakage
- Random Forest Regressor with configurable hyperparameters
- Evaluation with MAE and RMSE metrics
- Interactive Streamlit web app: upload any CSV and forecast any column
- Actual vs Predicted visualisation rendered in the browser
- Feature importance chart showing which signals the model relied on most
- Download predictions as a CSV directly from the app
- Automated test suite (pytest) run on every push with GitHub Actions

---

## Results

Trained on the Delhi Daily Climate dataset (2013–2017) and evaluated on the most recent 20% of the data, which the model never saw during training:

| Metric | Score |
|--------|-------|
| MAE    | 1.27°C |
| RMSE   | 1.66°C |

Each prediction is **one day ahead**: the model uses the previous days' actual temperatures to predict the next day's. On average its prediction is within about 1.27°C of the real temperature.

---

## Avoiding Data Leakage

Time series models are easy to evaluate too optimistically if information from the future leaks into training. This project guards against that in two ways:

- **Chronological split:** The last 20% of days form the test set, with no shuffling, so the model is only ever trained on the past.
- **Features built from earlier days only:** Lags use previous days, and the rolling mean and standard deviation are computed over the **previous** 7 days, so a date's own temperature never appears in its own features.

Both are covered by automated tests. An early version of this project included the current day inside the rolling window. The leakage tests caught it, and fixing it moved the scores from 1.17°C MAE / 1.55°C RMSE to the 1.27°C / 1.66°C reported above.

---

## Project Structure

```
DataForcastingModel_2026/
│
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions: runs the tests on every push
├── data/                        # Raw dataset (not on Git)
├── outputs/
│   └── plots/                   # Forecast plot, generated when main.py runs
├── src/
│   ├── data_loader.py           # Data ingestion and cleaning
│   ├── evaluate.py              # Evaluation metrics and plot
│   ├── features.py              # Feature engineering
│   └── model.py                 # Model training and splitting
├── tests/
│   ├── conftest.py              # Shared fake datasets for the tests
│   ├── test_data_loader.py
│   ├── test_features.py
│   ├── test_model.py
│   ├── test_evaluate.py
│   └── test_pipeline.py
├── app.py                       # Streamlit web application
├── main.py                      # CLI pipeline entry point
├── pytest.ini                   # pytest configuration
├── requirements.txt             # Project dependencies
├── requirements-dev.txt         # Dependencies needed to run the tests
├── .gitignore
└── README.md
```

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/wormald03/DataForcastingModel_2026.git
cd DataForcastingModel_2026
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 4. Add your dataset
Download the Delhi Daily Climate dataset from Kaggle and place `DailyDelhiClimateTrain.csv` inside the `data/` folder.

### 5a. Run the CLI pipeline
```bash
python main.py
```

### 5b. Run the Streamlit app
```bash
streamlit run app.py
```

---

## Streamlit App

The web app allows anyone to use the forecasting pipeline without touching any code:

- **Upload** any time series CSV
- **Select** the date column and target column to forecast
- **Adjust** test set size and number of trees via sliders
- **View** the full time series, actual vs predicted chart, and feature importance
- **Download** predictions as a CSV

---

## Features Used

| Feature | Description |
|---|---|
| `lag_1` | Previous day's value |
| `lag_7` | Value from 7 days ago |
| `rolling_mean_7` | Average of the previous 7 days (excludes the day being predicted) |
| `rolling_std_7` | Standard deviation of the previous 7 days (excludes the day being predicted) |
| `month` | Month of year (1–12), captures annual seasonality |
| `day_of_week` | Day of week (0=Monday, 6=Sunday), captures weekly patterns |

The first 7 days of data are dropped, because they don't have a full week of history.

---

## Model

- **Algorithm:** Random Forest Regressor
- **Library:** scikit-learn
- **Trees:** 100 estimators (fixed random seed, so results are reproducible)
- **Train/Test Split:** 80% / 20% (chronological, no shuffling to prevent data leakage)
- **Forecast type:** One day ahead, using actual previous values
- **Evaluation Metrics:** MAE, RMSE

---

## Testing

The project has an automated test suite using [pytest](https://pytest.org). The tests generate small fake datasets, so the Kaggle file isn't needed.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

| Area | What the tests check |
|---|---|
| Data loading | Dates are parsed, sorted and set as the index, and rows with missing values are dropped |
| Feature engineering | Lag, rolling and calendar features have the right values, and rows without enough history are dropped |
| Leakage | Changing a day's temperature never changes any feature for that same day |
| Model | Only the six feature columns are used, the split is chronological and about 80/20, and training is reproducible |
| Evaluation | MAE and RMSE match hand-calculated values, and the forecast plot is saved |
| Pipeline | The `main.py` steps run end to end on fake data |

**Continuous integration:** `.github/workflows/ci.yml` runs the full suite on Python 3.10 and 3.12 for every push and pull request.

---

## Limitations

- **One day ahead only:** Predictions use real previous temperatures. It doesn't forecast several days ahead, which would need predictions fed back in as inputs.
- **Single evaluation:** The scores come from one chronological train/test split on one city's data (roughly four years), so they are one estimate, not a cross-validated one.
- **Range of values:** Random forests can't predict outside the range of values seen in training, so a strong long-term trend would be underestimated.
- **No baseline comparison yet:** The scores aren't compared with a simple baseline such as "tomorrow = today".

---

## Future Improvements

- [x] Automated tests, including data leakage checks
- [x] GitHub Actions workflow to run the tests
- [ ] Compare against a persistence baseline ("tomorrow = today") and a seasonal baseline
- [ ] Implement time series cross-validation
- [ ] Add XGBoost as an alternative model and compare performance
- [ ] Add multivariate forecasting using humidity and wind speed as additional inputs
- [ ] Forecast several days ahead
- [ ] Explore ARIMA and Facebook Prophet
- [ ] Add confidence intervals to the forecast plot

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10+ | Core language |
| pandas | Data manipulation |
| numpy | Numerical computing |
| scikit-learn | ML model and evaluation |
| matplotlib | Visualisation |
| Streamlit | Interactive web application |
| pytest | Automated testing |
| GitHub Actions | Continuous integration |

---

## Dataset

**Delhi Daily Climate** is daily weather data for Delhi, containing mean temperature, humidity, wind speed, and mean pressure. This project uses the training file, `DailyDelhiClimateTrain.csv`, which covers roughly four years from 2013.

Source: [Kaggle: sumanthvrao/daily-climate-time-series-data](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data)

> The raw data file is not tracked in this repository. Download it from Kaggle and place it in the `data/` folder.

---

## Author

**Ewan**
[GitHub](https://github.com/wormald03) · [LinkedIn](https://linkedin.com/in/ewan-wormald)
