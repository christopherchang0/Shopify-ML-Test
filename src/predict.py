"""
Prediction script for Shopify stock prices
"""
import sys
import os
import pandas as pd
import numpy as np
import argparse
from datetime import datetime, timedelta

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from data_preprocessing import load_data, prepare_data
from feature_engineering import add_technical_indicators, add_time_features
from models import (LinearRegressionModel, RandomForestModel,
                    GradientBoostingModel, LSTMModel)


def load_trained_model(model_type: str):
    """
    Load a trained model from disk

    Args:
        model_type: Type of model ('linear_regression', 'random_forest', 'gradient_boosting', 'lstm')

    Returns:
        Loaded model
    """
    model_path = os.path.join(config.MODEL_DIR, f'{model_type}.pkl')

    if model_type == 'linear_regression':
        model = LinearRegressionModel()
    elif model_type == 'random_forest':
        model = RandomForestModel()
    elif model_type == 'gradient_boosting':
        model = GradientBoostingModel()
    elif model_type == 'lstm':
        model_path = os.path.join(config.MODEL_DIR, f'{model_type}.h5')
        # For LSTM, we need to know input shape - load latest data to infer
        df = load_data()
        df = add_technical_indicators(df)
        data_dict = prepare_data(df)
        input_shape = (config.PREDICTION_DAYS, data_dict['train_scaled'].shape[1])
        model = LSTMModel(input_shape=input_shape)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.load_model(model_path)
    return model


def predict_next_days(model, data_dict: dict, days: int = 7):
    """
    Predict stock prices for the next N days

    Args:
        model: Trained model
        data_dict: Data dictionary from prepare_data
        days: Number of days to predict

    Returns:
        DataFrame with predictions
    """
    # Get the last sequence from test data
    test_data = data_dict['test']
    last_date = test_data.index[-1]

    predictions = []
    dates = []

    # For simplicity, we'll use the last available data point features
    # In production, you'd want to update these features as you predict forward
    last_features = test_data.iloc[-1:].drop(columns=[config.TARGET_COLUMN])

    for i in range(1, days + 1):
        # Predict
        pred = model.predict(last_features)

        # Store prediction
        next_date = last_date + timedelta(days=i)
        predictions.append(pred[0])
        dates.append(next_date)

    # Create results DataFrame
    results_df = pd.DataFrame({
        'Date': dates,
        'Predicted_Close': predictions
    })

    return results_df


def predict_on_test_set(model, data_dict: dict):
    """
    Make predictions on the test set

    Args:
        model: Trained model
        data_dict: Data dictionary from prepare_data

    Returns:
        DataFrame with actual vs predicted values
    """
    test_data = data_dict['test']

    X_test = test_data.drop(columns=[config.TARGET_COLUMN])
    y_test = test_data[config.TARGET_COLUMN]

    # Make predictions
    predictions = model.predict(X_test)

    # Create results DataFrame
    results_df = pd.DataFrame({
        'Date': test_data.index,
        'Actual_Close': y_test.values,
        'Predicted_Close': predictions,
        'Difference': y_test.values - predictions,
        'Percent_Error': ((y_test.values - predictions) / y_test.values * 100)
    })

    return results_df


def main(model_type: str = 'random_forest', predict_future: bool = False, future_days: int = 7):
    """
    Main prediction pipeline

    Args:
        model_type: Type of model to use for prediction
        predict_future: Whether to predict future prices
        future_days: Number of days to predict into the future
    """
    print("=" * 60)
    print("SHOPIFY STOCK PRICE PREDICTION")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    df = load_data()
    print(f"Loaded {len(df)} rows of data")

    # Add features
    print("Engineering features...")
    df = add_technical_indicators(df)
    df = add_time_features(df)

    # Prepare data
    print("Preparing data...")
    data_dict = prepare_data(df)

    # Load trained model
    print(f"\nLoading {model_type} model...")
    try:
        model = load_trained_model(model_type)
        print(f"Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print(f"Please train the model first using: python train.py")
        return

    # Make predictions on test set
    print("\nMaking predictions on test set...")
    test_predictions = predict_on_test_set(model, data_dict)

    print("\nTest Set Predictions (Last 10 days):")
    print(test_predictions.tail(10).to_string(index=False))

    # Calculate metrics
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    rmse = np.sqrt(mean_squared_error(test_predictions['Actual_Close'],
                                       test_predictions['Predicted_Close']))
    mae = mean_absolute_error(test_predictions['Actual_Close'],
                              test_predictions['Predicted_Close'])
    r2 = r2_score(test_predictions['Actual_Close'],
                  test_predictions['Predicted_Close'])

    print(f"\nModel Performance:")
    print(f"  RMSE: ${rmse:.2f}")
    print(f"  MAE:  ${mae:.2f}")
    print(f"  R²:   {r2:.4f}")

    # Save test predictions
    output_file = os.path.join(config.MODEL_DIR, f'{model_type}_test_predictions.csv')
    test_predictions.to_csv(output_file, index=False)
    print(f"\nTest predictions saved to: {output_file}")

    # Predict future if requested
    if predict_future:
        print(f"\n" + "=" * 60)
        print(f"Predicting next {future_days} days...")
        print("=" * 60)

        future_predictions = predict_next_days(model, data_dict, days=future_days)

        print("\nFuture Predictions:")
        print(future_predictions.to_string(index=False))

        # Save future predictions
        future_output_file = os.path.join(config.MODEL_DIR,
                                         f'{model_type}_future_predictions.csv')
        future_predictions.to_csv(future_output_file, index=False)
        print(f"\nFuture predictions saved to: {future_output_file}")

    print("\n" + "=" * 60)
    print("Prediction completed!")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict Shopify stock prices')
    parser.add_argument('--model', type=str, default='random_forest',
                       choices=['linear_regression', 'random_forest', 'gradient_boosting', 'lstm'],
                       help='Model to use for prediction')
    parser.add_argument('--future', action='store_true',
                       help='Predict future prices')
    parser.add_argument('--days', type=int, default=7,
                       help='Number of days to predict into future')

    args = parser.parse_args()

    main(model_type=args.model, predict_future=args.future, future_days=args.days)
