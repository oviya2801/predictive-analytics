"""
Predictive Analytics - Standalone Analysis & Visualization Script
Run this for terminal-based output with matplotlib charts saved as PNG.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from models.predictive_model import run_full_analysis


def print_banner():
    print("\n" + "="*60)
    print("   PREDICTIVE ANALYTICS PIPELINE")
    print("   Regression + Time-Series Forecasting")
    print("="*60)


def print_report(results):
    """Print detailed text report."""
    stats = {
        'records': len(results['clean_df']),
        'outliers': results['outliers_removed'],
        'train': results['train_size'],
        'test': results['test_size']
    }
    lin = results['linear_result']['metrics']
    poly = results['poly_result']['metrics']

    print(f"\n📊 Dataset: {results['dataset_type'].upper()}")
    print(f"   Records: {stats['records']} | Outliers removed: {stats['outliers']}")
    print(f"   Train/Test: {stats['train']}/{stats['test']} ({stats['train']/stats['records']*100:.0f}%/{stats['test']/stats['records']*100:.0f}%)")

    print("\n📈 LINEAR REGRESSION METRICS")
    print(f"   R²:    {lin['R2']:.4f}  {'✅ Excellent' if lin['R2']>0.85 else '⚠️  Moderate' if lin['R2']>0.5 else '❌ Poor'}")
    print(f"   RMSE:  {lin['RMSE']:.4f}")
    print(f"   MAE:   {lin['MAE']:.4f}")
    print(f"   MAPE:  {lin['MAPE']:.2f}%")

    print("\n🔵 POLYNOMIAL REGRESSION METRICS (degree=3)")
    print(f"   R²:    {poly['R2']:.4f}  {'✅ Excellent' if poly['R2']>0.85 else '⚠️  Moderate' if poly['R2']>0.5 else '❌ Poor'}")
    print(f"   RMSE:  {poly['RMSE']:.4f}")
    print(f"   MAE:   {poly['MAE']:.4f}")
    print(f"   MAPE:  {poly['MAPE']:.2f}%")

    print("\n🔮 FORECAST (Next 6 months):")
    fc_dates = results['future_dates'][:6]
    ma_fc = results['ma_forecast'][:6]
    es_fc = results['es_forecast'][:6]
    print(f"   {'Month':<12} {'MA Forecast':>14} {'ES Forecast':>14}")
    print(f"   {'-'*40}")
    for d, ma, es in zip(fc_dates, ma_fc, es_fc):
        print(f"   {d.strftime('%b %Y'):<12} {ma:>14.2f} {es:>14.2f}")


def create_visualizations(results, save_path='output'):
    """Create and save matplotlib visualization."""
    os.makedirs(save_path, exist_ok=True)

    plt.style.use('dark_background')
    fig = plt.figure(figsize=(18, 12), facecolor='#070a12')
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    colors = {
        'train': '#00e5ff',
        'test': '#ff6b35',
        'linear': '#22c55e',
        'poly': '#a855f7',
        'ma': '#f59e0b',
        'es': '#ec4899',
        'bg': '#0d1220',
        'grid': '#1e2d47'
    }

    featured_df = results['featured_df']
    split = results['train_size']

    # --- Plot 1: Full historical data ---
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor(colors['bg'])
    dates = featured_df['date']
    vals = featured_df['value']

    ax1.plot(dates[:split], vals[:split], color=colors['train'], linewidth=1.5, label='Train Data', alpha=0.9)
    ax1.plot(dates[split:], vals[split:], color=colors['test'], linewidth=1.5, label='Test Data', alpha=0.9)
    ax1.fill_between(dates[:split], vals[:split], alpha=0.1, color=colors['train'])

    ax1.set_title(f"Historical Data — {results['dataset_type'].title()}", color='white', fontsize=12, fontweight='bold', pad=10)
    ax1.legend(loc='upper left', fontsize=9, facecolor=colors['bg'])
    ax1.grid(color=colors['grid'], alpha=0.5, linewidth=0.5)
    ax1.tick_params(colors='#64748b')
    ax1.spines['bottom'].set_color(colors['grid'])
    ax1.spines['left'].set_color(colors['grid'])
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # --- Plot 2: Metrics bar ---
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor(colors['bg'])
    lin_m = results['linear_result']['metrics']
    poly_m = results['poly_result']['metrics']
    metric_labels = ['R²', 'RMSE\n(norm)', 'MAE\n(norm)']

    lin_vals_norm = [lin_m['R2'], min(lin_m['RMSE']/100, 1), min(lin_m['MAE']/100, 1)]
    poly_vals_norm = [poly_m['R2'], min(poly_m['RMSE']/100, 1), min(poly_m['MAE']/100, 1)]
    x = np.arange(len(metric_labels))
    w = 0.35
    ax2.bar(x - w/2, lin_vals_norm, w, color=colors['linear'], alpha=0.8, label='Linear', zorder=3)
    ax2.bar(x + w/2, poly_vals_norm, w, color=colors['poly'], alpha=0.8, label='Polynomial', zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metric_labels, color='#64748b', fontsize=9)
    ax2.set_title("Model Metrics Comparison", color='white', fontsize=11, fontweight='bold', pad=10)
    ax2.legend(fontsize=9, facecolor=colors['bg'])
    ax2.grid(color=colors['grid'], alpha=0.5, linewidth=0.5, axis='y')
    ax2.tick_params(colors='#64748b')
    ax2.spines['bottom'].set_color(colors['grid'])
    ax2.spines['left'].set_color(colors['grid'])
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # --- Plot 3: Regression fits ---
    ax3 = fig.add_subplot(gs[1, :2])
    ax3.set_facecolor(colors['bg'])

    # Reconstruct full predictions for visualization
    from models.predictive_model import PredictiveModels, DataPreprocessor
    preprocessor = DataPreprocessor()
    full_feat = preprocessor.prepare_features(featured_df)
    feature_cols = ['time_index', 'sin_month', 'cos_month']
    X = full_feat[feature_cols].values
    y = full_feat['value'].values
    pm = PredictiveModels()
    pm.linear_regression(X[:split], y[:split], X[split:], y[split:], feature_cols)
    pm.polynomial_regression(X[:split], y[:split], X[split:], y[split:])
    lin_pred = pm.models['linear'].predict(X)
    poly_pred = pm.models['polynomial'].predict(X)

    ax3.plot(dates, vals, color='#94a3b8', linewidth=1, alpha=0.6, label='Actual')
    ax3.plot(dates, lin_pred, color=colors['linear'], linewidth=2, linestyle='--', label='Linear Fit')
    ax3.plot(dates, poly_pred, color=colors['poly'], linewidth=2, linestyle=':', label='Polynomial Fit')
    ax3.axvline(x=dates.iloc[split], color='#ff6b35', linewidth=1, alpha=0.5, linestyle='-.')

    ax3.set_title("Regression Model Fits", color='white', fontsize=12, fontweight='bold', pad=10)
    ax3.legend(loc='upper left', fontsize=9, facecolor=colors['bg'])
    ax3.grid(color=colors['grid'], alpha=0.5, linewidth=0.5)
    ax3.tick_params(colors='#64748b')
    ax3.spines['bottom'].set_color(colors['grid'])
    ax3.spines['left'].set_color(colors['grid'])
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)

    # --- Plot 4: Forecast ---
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.set_facecolor(colors['bg'])

    future_dates = results['future_dates']
    ma_fc = results['ma_forecast']
    es_fc = results['es_forecast']

    # Last 12 months + forecast
    last12_dates = dates.iloc[-12:]
    last12_vals = vals.iloc[-12:]
    ax4.plot(range(12), last12_vals.values, color=colors['train'], linewidth=1.5, label='Recent')
    ax4.plot(range(12, 12 + len(ma_fc)), ma_fc, color=colors['ma'], linewidth=2, marker='o', markersize=4, label='MA Forecast')
    ax4.plot(range(12, 12 + len(es_fc)), es_fc, color=colors['es'], linewidth=2, marker='s', markersize=4, label='ES Forecast')
    ax4.axvline(x=11.5, color='white', linewidth=0.8, alpha=0.4, linestyle='--')

    ax4.set_title("Future Forecast", color='white', fontsize=11, fontweight='bold', pad=10)
    ax4.legend(fontsize=8, facecolor=colors['bg'])
    ax4.grid(color=colors['grid'], alpha=0.5, linewidth=0.5)
    ax4.tick_params(colors='#64748b')
    ax4.spines['bottom'].set_color(colors['grid'])
    ax4.spines['left'].set_color(colors['grid'])
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)

    # Title
    fig.suptitle('Predictive Analytics Dashboard', color='white', fontsize=16, fontweight='bold', y=0.98)

    out_file = os.path.join(save_path, f'analysis_{results["dataset_type"]}.png')
    plt.savefig(out_file, dpi=150, bbox_inches='tight', facecolor='#070a12')
    plt.close()
    print(f"\n✅ Chart saved: {out_file}")
    return out_file


def main():
    datasets = ['sales', 'temperature', 'stock', 'energy']
    selected = sys.argv[1] if len(sys.argv) > 1 else 'sales'
    if selected not in datasets:
        print(f"Unknown dataset. Choose from: {datasets}")
        sys.exit(1)

    print_banner()
    print(f"\n⚙️  Loading dataset: {selected}...")
    results = run_full_analysis(selected, forecast_months=12)
    print_report(results)
    create_visualizations(results)
    print("\n" + "="*60)
    print("  Analysis complete!")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
