"""
Visualization utilities for stock prediction analysis
"""
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from data_preprocessing import load_data, prepare_data
from feature_engineering import add_technical_indicators


def plot_stock_history(df: pd.DataFrame, save_path: str = None):
    """
    Plot historical stock prices

    Args:
        df: DataFrame with stock data
        save_path: Path to save the plot
    """
    plt.figure(figsize=(15, 8))

    # Plot closing price
    plt.subplot(2, 1, 1)
    plt.plot(df.index, df['Close'], label='Close Price', color='blue', linewidth=2)
    if 'SMA_20' in df.columns:
        plt.plot(df.index, df['SMA_20'], label='20-Day SMA', color='orange', alpha=0.7)
    if 'SMA_50' in df.columns:
        plt.plot(df.index, df['SMA_50'], label='50-Day SMA', color='green', alpha=0.7)

    plt.title('Shopify Stock Price History', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price ($)', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot volume
    if 'Volume' in df.columns:
        plt.subplot(2, 1, 2)
        plt.bar(df.index, df['Volume'], color='gray', alpha=0.5)
        plt.title('Trading Volume', fontsize=14)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Volume', fontsize=12)
        plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_predictions(predictions_df: pd.DataFrame, title: str = "Predictions vs Actual",
                    save_path: str = None):
    """
    Plot actual vs predicted values

    Args:
        predictions_df: DataFrame with 'Actual_Close' and 'Predicted_Close' columns
        title: Plot title
        save_path: Path to save the plot
    """
    plt.figure(figsize=(15, 8))

    # Plot actual vs predicted
    plt.subplot(2, 1, 1)
    plt.plot(predictions_df['Date'], predictions_df['Actual_Close'],
            label='Actual', color='blue', linewidth=2, marker='o', markersize=3)
    plt.plot(predictions_df['Date'], predictions_df['Predicted_Close'],
            label='Predicted', color='red', linewidth=2, marker='x', markersize=3)

    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price ($)', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot error
    plt.subplot(2, 1, 2)
    plt.bar(predictions_df['Date'], predictions_df['Difference'],
           color='purple', alpha=0.6)
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    plt.title('Prediction Error (Actual - Predicted)', fontsize=14)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Error ($)', fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 20,
                           save_path: str = None):
    """
    Plot feature importance

    Args:
        importance_df: DataFrame with 'feature' and 'importance' columns
        top_n: Number of top features to display
        save_path: Path to save the plot
    """
    plt.figure(figsize=(12, 8))

    top_features = importance_df.head(top_n)

    plt.barh(range(len(top_features)), top_features['importance'], color='steelblue')
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'Top {top_n} Most Important Features', fontsize=16, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_correlation_matrix(df: pd.DataFrame, save_path: str = None):
    """
    Plot correlation matrix of features

    Args:
        df: DataFrame with features
        save_path: Path to save the plot
    """
    # Select numeric columns
    numeric_df = df.select_dtypes(include=[np.number])

    # Calculate correlation
    correlation = numeric_df.corr()

    # Plot
    plt.figure(figsize=(14, 12))
    sns.heatmap(correlation, annot=False, cmap='coolwarm', center=0,
                square=True, linewidths=0.5)
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_model_comparison(results_dict: dict, save_path: str = None):
    """
    Plot comparison of different models

    Args:
        results_dict: Dictionary with model results
        save_path: Path to save the plot
    """
    models = list(results_dict.keys())
    metrics = ['rmse', 'mae', 'r2']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, metric in enumerate(metrics):
        values = [results_dict[model]['metrics'][metric] for model in models]

        axes[idx].bar(models, values, color='steelblue', alpha=0.7)
        axes[idx].set_title(metric.upper(), fontsize=14, fontweight='bold')
        axes[idx].set_ylabel('Value', fontsize=12)
        axes[idx].tick_params(axis='x', rotation=45)
        axes[idx].grid(True, alpha=0.3, axis='y')

    plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


def create_analysis_report(save_dir: str = None):
    """
    Create a comprehensive visual analysis report

    Args:
        save_dir: Directory to save plots
    """
    if save_dir is None:
        save_dir = os.path.join(config.BASE_DIR, 'visualizations')

    os.makedirs(save_dir, exist_ok=True)

    print("Creating visual analysis report...")

    # Load data
    print("Loading data...")
    df = load_data()

    # Add technical indicators
    print("Adding technical indicators...")
    df_features = add_technical_indicators(df)

    # Plot 1: Stock history
    print("Creating stock history plot...")
    plot_stock_history(df_features,
                      save_path=os.path.join(save_dir, 'stock_history.png'))

    # Plot 2: Correlation matrix
    print("Creating correlation matrix...")
    plot_correlation_matrix(df_features,
                           save_path=os.path.join(save_dir, 'correlation_matrix.png'))

    # Plot 3: Load and visualize predictions if available
    model_types = ['random_forest', 'gradient_boosting', 'linear_regression']
    for model_type in model_types:
        pred_file = os.path.join(config.MODEL_DIR, f'{model_type}_test_predictions.csv')
        if os.path.exists(pred_file):
            print(f"Creating prediction plot for {model_type}...")
            pred_df = pd.read_csv(pred_file)
            pred_df['Date'] = pd.to_datetime(pred_df['Date'])

            plot_predictions(pred_df,
                           title=f"{model_type.replace('_', ' ').title()} - Predictions vs Actual",
                           save_path=os.path.join(save_dir, f'{model_type}_predictions.png'))

    print(f"\nAll visualizations saved to: {save_dir}")
    print("Analysis report created successfully!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Create visualizations for stock analysis')
    parser.add_argument('--output-dir', type=str, default='visualizations',
                       help='Directory to save visualizations')

    args = parser.parse_args()

    create_analysis_report(save_dir=args.output_dir)
