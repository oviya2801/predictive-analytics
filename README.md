# Predictive Analytics Dashboard

A full-stack predictive analytics application with regression models, time-series forecasting, and an interactive web dashboard.

---

## Features

- **Data Preprocessing**: Automated cleaning, outlier removal (IQR method), and feature engineering
- **Regression Models**: Linear and Polynomial regression with train/test evaluation
- **Time-Series Forecasting**: Moving Average (MA) and Exponential Smoothing (ES)
- **Model Evaluation**: R², RMSE, MAE, MAPE metrics
- **Web Dashboard**: Interactive Chart.js visualizations with 4 sample datasets
- **CLI Tool**: Terminal analysis with matplotlib charts exported as PNG

---

## Datasets Included

| Dataset | Description |
|---------|-------------|
| `sales` | Monthly sales revenue with seasonal growth trend |
| `temperature` | Average temperature with annual climate cycles |
| `stock` | Simulated stock price with stochastic returns |
| `energy` | Energy consumption with efficiency decline trend |

---

## Project Structure

```
predictive_analytics/
├── app.py                        # Flask web application
├── analyze.py                    # CLI analysis + matplotlib charts
├── requirements.txt
├── models/
│   └── predictive_model.py       # Core ML models
└── templates/
    └── index.html                # Interactive dashboard
```

---

## Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Web Dashboard

```bash
python app.py
```

Then open: [http://localhost:5000](http://localhost:5000)

### 3. Run CLI Analysis

```bash
# Analyze sales dataset (default)
python analyze.py sales

# Analyze other datasets
python analyze.py temperature
python analyze.py stock
python analyze.py energy
```

Charts are saved to `output/analysis_<dataset>.png`

---

## Models Explained

### Linear Regression
Fits a straight-line relationship between time index + Fourier seasonality features and the target value.

### Polynomial Regression (degree=3)
Extends linear regression with higher-order terms to capture non-linear trends.

### Moving Average (MA)
Averages the last N observations to smooth noise and project forward.

### Exponential Smoothing (ES)
Weighs recent observations more heavily using a decay factor (α = 0.3).

---

## Metrics Guide

| Metric | Meaning | Ideal |
|--------|---------|-------|
| R² | Proportion of variance explained | Close to 1.0 |
| RMSE | Root Mean Square Error | Lower is better |
| MAE | Mean Absolute Error | Lower is better |
| MAPE | Mean Absolute % Error | Lower is better |

---

## Technologies

- **Python 3.10+**
- **scikit-learn** — regression models
- **pandas / numpy** — data preprocessing
- **Flask** — web server
- **Chart.js** — dashboard charts
- **matplotlib** — CLI chart export
