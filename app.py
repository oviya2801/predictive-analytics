"""
Predictive Analytics Dashboard - Flask Web Application
"""

from flask import Flask, render_template, jsonify, request
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))
from predictive_model import run_full_analysis, DataPreprocessor

app = Flask(__name__)


def serialize_results(results):
    """Convert numpy/pandas objects to JSON-serializable format."""
    featured_df = results['featured_df']
    series = results['series']
    future_dates = results['future_dates']

    # Historical data
    historical = {
        'dates': featured_df['date'].dt.strftime('%Y-%m').tolist(),
        'values': featured_df['value'].round(2).tolist(),
    }

    # Train/test split index
    split = results['train_size']

    # Regression predictions on test set
    test_dates = featured_df['date'].iloc[split:].dt.strftime('%Y-%m').tolist()

    # Build full linear prediction line
    preprocessor = DataPreprocessor()
    full_featured = preprocessor.prepare_features(featured_df)
    feature_cols = ['time_index', 'sin_month', 'cos_month']
    X_full = full_featured[feature_cols].values

    linear_model = None
    poly_model = None
    try:
        from models.predictive_model import PredictiveModels
        pm = PredictiveModels()
        X = full_featured[feature_cols].values
        y = full_featured['value'].values
        split_idx = results['train_size']
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        pm.linear_regression(X_train, y_train, X_test, y_test, feature_cols)
        pm.polynomial_regression(X_train, y_train, X_test, y_test)
        lin_full_pred = pm.models['linear'].predict(X_full)
        poly_full_pred = pm.models['polynomial'].predict(X_full)
    except Exception:
        lin_full_pred = full_featured['value'].values
        poly_full_pred = full_featured['value'].values

    # Moving average
    ma_smoothed = results['ma_smoothed'].dropna()
    ma_dates = ma_smoothed.index.strftime('%Y-%m').tolist()
    ma_values = ma_smoothed.round(2).tolist()

    # Forecasts
    future_date_strs = future_dates.strftime('%Y-%m').tolist()
    ma_forecast = results['ma_forecast'].round(2).tolist()
    es_forecast = results['es_forecast'].round(2).tolist()

    # Metrics
    lin_metrics = results['linear_result']['metrics']
    poly_metrics = results['poly_result']['metrics']

    return {
        'historical': historical,
        'split_index': split,
        'train_dates': featured_df['date'].iloc[:split].dt.strftime('%Y-%m').tolist(),
        'train_values': featured_df['value'].iloc[:split].round(2).tolist(),
        'test_dates': test_dates,
        'test_values': featured_df['value'].iloc[split:].round(2).tolist(),
        'linear_full': {
            'dates': featured_df['date'].dt.strftime('%Y-%m').tolist(),
            'values': lin_full_pred.round(2).tolist()
        },
        'poly_full': {
            'dates': featured_df['date'].dt.strftime('%Y-%m').tolist(),
            'values': poly_full_pred.round(2).tolist()
        },
        'ma_smoothed': {'dates': ma_dates, 'values': ma_values},
        'forecast': {
            'dates': future_date_strs,
            'ma': ma_forecast,
            'es': es_forecast
        },
        'metrics': {
            'linear': lin_metrics,
            'polynomial': poly_metrics
        },
        'stats': {
            'total_records': len(featured_df),
            'outliers_removed': results['outliers_removed'],
            'train_size': results['train_size'],
            'test_size': results['test_size'],
            'date_range': f"{featured_df['date'].min().strftime('%b %Y')} – {featured_df['date'].max().strftime('%b %Y')}",
            'category': featured_df['category'].iloc[0]
        }
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    dataset_type = data.get('dataset', 'sales')
    forecast_months = int(data.get('forecast_months', 12))

    try:
        results = run_full_analysis(dataset_type, forecast_months)
        serialized = serialize_results(results)
        return jsonify({'success': True, 'data': serialized})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/datasets', methods=['GET'])
def get_datasets():
    datasets = [
        {'id': 'sales', 'name': 'Sales Revenue', 'icon': '📈', 'desc': 'Monthly sales with seasonal trends'},
        {'id': 'temperature', 'name': 'Temperature', 'icon': '🌡️', 'desc': 'Climate data with annual cycles'},
        {'id': 'stock', 'name': 'Stock Price', 'icon': '💹', 'desc': 'Simulated market price series'},
        {'id': 'energy', 'name': 'Energy Usage', 'icon': '⚡', 'desc': 'Power consumption patterns'}
    ]
    return jsonify(datasets)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
