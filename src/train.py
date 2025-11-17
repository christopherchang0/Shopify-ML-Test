"""
Training script for Shopify stock prediction models
"""
import sys
import os
import pandas as pd
import numpy as np
import argparse

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from data_preprocessing import load_data, prepare_data, prepare_sequences
from feature_engineering import add_technical_indicators, add_time_features
from models import (LinearRegressionModel, RandomForestModel,
                    GradientBoostingModel, LSTMModel)


def train_traditional_models(data_dict: dict, target_column: str = 'Close'):
    """
    Train traditional ML models (Linear Regression, Random Forest, Gradient Boosting)

    Args:
        data_dict: Dictionary containing preprocessed data
        target_column: Name of the target column

    Returns:
        Dictionary of trained models and their evaluation metrics
    """
    results = {}

    # Prepare X and y
    train_df = data_dict['train']
    test_df = data_dict['test']

    # Separate features and target
    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]
    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]

    print(f"\nTraining shape: {X_train.shape}")
    print(f"Testing shape: {X_test.shape}")
    print(f"Features: {list(X_train.columns)}\n")

    # 1. Linear Regression
    print("=" * 60)
    print("Training Linear Regression Model...")
    print("=" * 60)
    lr_model = LinearRegressionModel()
    lr_model.train(X_train, y_train)
    lr_metrics = lr_model.evaluate(X_test, y_test)
    lr_model.save_model()

    print(f"Linear Regression Metrics:")
    print(f"  RMSE: ${lr_metrics['rmse']:.2f}")
    print(f"  MAE:  ${lr_metrics['mae']:.2f}")
    print(f"  R²:   {lr_metrics['r2']:.4f}")

    results['linear_regression'] = {
        'model': lr_model,
        'metrics': lr_metrics
    }

    # 2. Random Forest
    print("\n" + "=" * 60)
    print("Training Random Forest Model...")
    print("=" * 60)
    rf_model = RandomForestModel()
    rf_model.train(X_train, y_train)
    rf_metrics = rf_model.evaluate(X_test, y_test)
    rf_model.save_model()

    print(f"Random Forest Metrics:")
    print(f"  RMSE: ${rf_metrics['rmse']:.2f}")
    print(f"  MAE:  ${rf_metrics['mae']:.2f}")
    print(f"  R²:   {rf_metrics['r2']:.4f}")

    # Feature importance
    feature_importance = rf_model.get_feature_importance(list(X_train.columns))
    print(f"\nTop 10 Important Features:")
    print(feature_importance.head(10).to_string(index=False))

    results['random_forest'] = {
        'model': rf_model,
        'metrics': rf_metrics,
        'feature_importance': feature_importance
    }

    # 3. Gradient Boosting
    print("\n" + "=" * 60)
    print("Training Gradient Boosting Model...")
    print("=" * 60)
    gb_model = GradientBoostingModel()
    gb_model.train(X_train, y_train)
    gb_metrics = gb_model.evaluate(X_test, y_test)
    gb_model.save_model()

    print(f"Gradient Boosting Metrics:")
    print(f"  RMSE: ${gb_metrics['rmse']:.2f}")
    print(f"  MAE:  ${gb_metrics['mae']:.2f}")
    print(f"  R²:   {gb_metrics['r2']:.4f}")

    results['gradient_boosting'] = {
        'model': gb_model,
        'metrics': gb_metrics
    }

    return results


def train_lstm_model(data_dict: dict):
    """
    Train LSTM model for time series prediction

    Args:
        data_dict: Dictionary containing preprocessed data with sequences

    Returns:
        Dictionary with LSTM model and metrics
    """
    print("\n" + "=" * 60)
    print("Training LSTM Model...")
    print("=" * 60)

    try:
        X_train = data_dict['X_train_seq']
        y_train = data_dict['y_train_seq']
        X_test = data_dict['X_test_seq']
        y_test = data_dict['y_test_seq']

        print(f"LSTM Training shape: {X_train.shape}")
        print(f"LSTM Testing shape: {X_test.shape}")

        # Build and train LSTM
        input_shape = (X_train.shape[1], X_train.shape[2])
        lstm_model = LSTMModel(input_shape=input_shape)
        lstm_model.train(X_train, y_train, X_test, y_test)

        # Evaluate
        lstm_metrics = lstm_model.evaluate(X_test, y_test)
        lstm_model.save_model()

        print(f"\nLSTM Metrics:")
        print(f"  RMSE: ${lstm_metrics['rmse']:.2f}")
        print(f"  MAE:  ${lstm_metrics['mae']:.2f}")
        print(f"  R²:   {lstm_metrics['r2']:.4f}")

        return {
            'lstm': {
                'model': lstm_model,
                'metrics': lstm_metrics
            }
        }

    except Exception as e:
        print(f"Error training LSTM: {e}")
        print("Skipping LSTM model. Make sure TensorFlow is installed.")
        return {}


def main(use_lstm: bool = True, use_features: bool = True):
    """
    Main training pipeline

    Args:
        use_lstm: Whether to train LSTM model
        use_features: Whether to use engineered features
    """
    print("=" * 60)
    print("SHOPIFY STOCK PREDICTION MODEL TRAINING")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    df = load_data()
    print(f"Loaded {len(df)} rows of data")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    print(f"Columns: {list(df.columns)}")

    # Add features if requested
    if use_features:
        print("\nEngineering features...")
        df = add_technical_indicators(df)
        df = add_time_features(df)
        print(f"Total features after engineering: {len(df.columns)}")

    # Prepare data
    print("\nPreparing data for training...")
    data_dict = prepare_data(df)

    # Train traditional models
    traditional_results = train_traditional_models(data_dict)

    # Train LSTM if requested
    lstm_results = {}
    if use_lstm:
        data_dict = prepare_sequences(data_dict)
        lstm_results = train_lstm_model(data_dict)

    # Combine results
    all_results = {**traditional_results, **lstm_results}

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)

    comparison_df = pd.DataFrame({
        model_name: {
            'RMSE': f"${results['metrics']['rmse']:.2f}",
            'MAE': f"${results['metrics']['mae']:.2f}",
            'R²': f"{results['metrics']['r2']:.4f}"
        }
        for model_name, results in all_results.items()
    }).T

    print(comparison_df)

    # Find best model
    best_model = min(all_results.items(),
                     key=lambda x: x[1]['metrics']['rmse'])
    print(f"\nBest Model (by RMSE): {best_model[0].upper()}")
    print(f"RMSE: ${best_model[1]['metrics']['rmse']:.2f}")

    print("\n" + "=" * 60)
    print("Training completed! Models saved to 'models/' directory")
    print("=" * 60)

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Shopify stock prediction models')
    parser.add_argument('--no-lstm', action='store_true',
                       help='Skip LSTM model training')
    parser.add_argument('--no-features', action='store_true',
                       help='Skip feature engineering')

    args = parser.parse_args()

    main(use_lstm=not args.no_lstm, use_features=not args.no_features)
