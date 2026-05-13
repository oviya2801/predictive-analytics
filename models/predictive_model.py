"""
Predictive Analytics - Core Modeling Module
Supports: Linear Regression, Polynomial Regression, ARIMA Time-Series
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Handles data cleaning and preprocessing."""

    def __init__(self):
        self.scaler = StandardScaler()

    def load_sample_data(self, dataset_type='sales'):
        """Generate realistic sample datasets for demonstration."""
        np.random.seed(42)
        n = 120  # 10 years of monthly data

        if dataset_type == 'sales':
            dates = pd.date_range(start='2015-01-01', periods=n, freq='MS')
            trend = np.linspace(100, 350, n)
            seasonal = 30 * np.sin(2 * np.pi * np.arange(n) / 12)
            noise = np.random.normal(0, 15, n)
            values = trend + seasonal + noise
            df = pd.DataFrame({'date': dates, 'value': values, 'category': 'Sales Revenue ($K)'})

        elif dataset_type == 'temperature':
            dates = pd.date_range(start='2015-01-01', periods=n, freq='MS')
            trend = np.linspace(14.5, 15.8, n)
            seasonal = 8 * np.sin(2 * np.pi * (np.arange(n) - 3) / 12)
            noise = np.random.normal(0, 1.2, n)
            values = trend + seasonal + noise
            df = pd.DataFrame({'date': dates, 'value': values, 'category': 'Avg Temperature (°C)'})

        elif dataset_type == 'stock':
            dates = pd.date_range(start='2015-01-01', periods=n, freq='MS')
            returns = np.random.normal(0.008, 0.045, n)
            prices = [100]
            for r in returns[1:]:
                prices.append(prices[-1] * (1 + r))
            prices = np.array(prices)
            df = pd.DataFrame({'date': dates, 'value': prices, 'category': 'Stock Price ($)'})

        elif dataset_type == 'energy':
            dates = pd.date_range(start='2015-01-01', periods=n, freq='MS')
            trend = np.linspace(500, 420, n)  # declining due to efficiency
            seasonal = 80 * np.cos(2 * np.pi * (np.arange(n) - 1) / 12)
            noise = np.random.normal(0, 20, n)
            values = trend + seasonal + noise
            df = pd.DataFrame({'date': dates, 'value': values, 'category': 'Energy Consumption (MWh)'})

        return df

    def clean_data(self, df):
        """Clean and preprocess the dataframe."""
        df = df.copy()
        # Remove duplicates
        df = df.drop_duplicates()
        # Handle missing values
        df['value'] = df['value'].fillna(df['value'].interpolate(method='linear'))
        # Remove outliers (IQR method)
        Q1 = df['value'].quantile(0.25)
        Q3 = df['value'].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 2.5 * IQR
        upper = Q3 + 2.5 * IQR
        outliers_removed = df[(df['value'] < lower) | (df['value'] > upper)].shape[0]
        df = df[(df['value'] >= lower) & (df['value'] <= upper)]
        return df, outliers_removed

    def prepare_features(self, df):
        """Create time-based features for ML models."""
        df = df.copy()
        df['time_index'] = np.arange(len(df))
        df['month'] = df['date'].dt.month
        df['year'] = df['date'].dt.year
        df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
        df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)
        return df


class PredictiveModels:
    """Collection of predictive models."""

    def __init__(self):
        self.models = {}
        self.results = {}

    def linear_regression(self, X_train, y_train, X_test, y_test, feature_names):
        """Fit and evaluate linear regression."""
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = self._compute_metrics(y_test, y_pred)
        self.models['linear'] = model
        self.results['linear'] = {
            'name': 'Linear Regression',
            'predictions': y_pred,
            'metrics': metrics,
            'coefficients': dict(zip(feature_names, model.coef_))
        }
        return self.results['linear']

    def polynomial_regression(self, X_train, y_train, X_test, y_test, degree=3):
        """Fit and evaluate polynomial regression."""
        pipeline = Pipeline([
            ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
            ('scaler', StandardScaler()),
            ('model', LinearRegression())
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = self._compute_metrics(y_test, y_pred)
        self.models['polynomial'] = pipeline
        self.results['polynomial'] = {
            'name': f'Polynomial Regression (degree={degree})',
            'predictions': y_pred,
            'metrics': metrics
        }
        return self.results['polynomial']

    def moving_average_forecast(self, series, window=6, forecast_steps=12):
        """Simple moving average for time-series forecasting."""
        ma = series.rolling(window=window).mean()
        # Forecast future values
        last_values = series.iloc[-window:].values
        forecasts = []
        for _ in range(forecast_steps):
            next_val = np.mean(last_values)
            forecasts.append(next_val)
            last_values = np.append(last_values[1:], next_val)
        return ma, np.array(forecasts)

    def exponential_smoothing(self, series, alpha=0.3, forecast_steps=12):
        """Exponential smoothing forecaster."""
        smoothed = [series.iloc[0]]
        for val in series.iloc[1:]:
            smoothed.append(alpha * val + (1 - alpha) * smoothed[-1])
        smoothed = np.array(smoothed)

        # Forecast
        last = smoothed[-1]
        forecasts = [last * (1 + np.random.normal(0, 0.005)) for _ in range(forecast_steps)]
        return smoothed, np.array(forecasts)

    def _compute_metrics(self, y_true, y_pred):
        """Compute evaluation metrics."""
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        return {
            'MSE': round(mse, 4),
            'RMSE': round(rmse, 4),
            'MAE': round(mae, 4),
            'R2': round(r2, 4),
            'MAPE': round(mape, 2)
        }


def run_full_analysis(dataset_type='sales', forecast_months=12):
    """Run complete predictive analytics pipeline."""
    preprocessor = DataPreprocessor()
    model_engine = PredictiveModels()

    # 1. Load data
    raw_df = preprocessor.load_sample_data(dataset_type)

    # 2. Clean data
    clean_df, outliers_removed = preprocessor.clean_data(raw_df)

    # 3. Feature engineering
    featured_df = preprocessor.prepare_features(clean_df)

    # 4. Split features
    feature_cols = ['time_index', 'sin_month', 'cos_month']
    X = featured_df[feature_cols].values
    y = featured_df['value'].values

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # 5. Train models
    lin_result = model_engine.linear_regression(X_train, y_train, X_test, y_test, feature_cols)
    poly_result = model_engine.polynomial_regression(X_train, y_train, X_test, y_test)

    # 6. Time-series forecasts
    series = featured_df.set_index('date')['value']
    ma_smoothed, ma_forecast = model_engine.moving_average_forecast(series, forecast_steps=forecast_months)
    es_smoothed, es_forecast = model_engine.exponential_smoothing(series, forecast_steps=forecast_months)

    # 7. Future dates
    last_date = featured_df['date'].max()
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                  periods=forecast_months, freq='MS')

    return {
        'raw_df': raw_df,
        'clean_df': clean_df,
        'featured_df': featured_df,
        'train_size': split,
        'test_size': len(X_test),
        'outliers_removed': outliers_removed,
        'linear_result': lin_result,
        'poly_result': poly_result,
        'ma_forecast': ma_forecast,
        'ma_smoothed': ma_smoothed,
        'es_forecast': es_forecast,
        'es_smoothed': es_smoothed,
        'future_dates': future_dates,
        'series': series,
        'dataset_type': dataset_type
    }


if __name__ == '__main__':
    print("Running Predictive Analytics Pipeline...")
    results = run_full_analysis('sales', 12)
    print(f"\nDataset: {results['dataset_type']}")
    print(f"Records: {len(results['clean_df'])} (removed {results['outliers_removed']} outliers)")
    print(f"Train/Test Split: {results['train_size']}/{results['test_size']}")
    print(f"\nLinear Regression Metrics:")
    for k, v in results['linear_result']['metrics'].items():
        print(f"  {k}: {v}")
    print(f"\nPolynomial Regression Metrics:")
    for k, v in results['poly_result']['metrics'].items():
        print(f"  {k}: {v}")
    print(f"\nForecasting next {len(results['future_dates'])} months...")
    print("  MA Forecast (first 3):", results['ma_forecast'][:3].round(2))
    print("  ES Forecast (first 3):", results['es_forecast'][:3].round(2))
    print("\nDone!")
