"""
Quick Start Example for Shopify Stock Prediction

This script demonstrates how to use the ML models in a simple workflow.
Make sure you have the dataset in data/shopify_stock_data.csv before running.
"""
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src import config
from src.data_preprocessing import load_data, prepare_data
from src.feature_engineering import add_technical_indicators, add_time_features
from src.models import RandomForestModel


def main():
    """
    Quick start example workflow
    """
    print("=" * 60)
    print("SHOPIFY STOCK PREDICTION - QUICK START EXAMPLE")
    print("=" * 60)

    # Check if data file exists
    if not os.path.exists(config.DATA_FILE):
        print(f"\nERROR: Dataset not found at {config.DATA_FILE}")
        print("\nPlease download the dataset from:")
        print("https://www.kaggle.com/datasets/umerhaddii/shopify-stock-data-2025")
        print(f"\nAnd place it in: {config.DATA_FILE}")
        return

    # Step 1: Load data
    print("\n[1/5] Loading data...")
    df = load_data()
    print(f"  ✓ Loaded {len(df)} rows")
    print(f"  ✓ Date range: {df.index.min()} to {df.index.max()}")

    # Step 2: Add features
    print("\n[2/5] Engineering features...")
    df = add_technical_indicators(df)
    df = add_time_features(df)
    print(f"  ✓ Created {len(df.columns)} features")

    # Step 3: Prepare data
    print("\n[3/5] Preparing data for training...")
    data_dict = prepare_data(df)
    train_size = len(data_dict['train'])
    test_size = len(data_dict['test'])
    print(f"  ✓ Training samples: {train_size}")
    print(f"  ✓ Testing samples: {test_size}")

    # Step 4: Train model
    print("\n[4/5] Training Random Forest model...")
    X_train = data_dict['train'].drop(columns=[config.TARGET_COLUMN])
    y_train = data_dict['train'][config.TARGET_COLUMN]
    X_test = data_dict['test'].drop(columns=[config.TARGET_COLUMN])
    y_test = data_dict['test'][config.TARGET_COLUMN]

    model = RandomForestModel()
    model.train(X_train, y_train)
    print("  ✓ Model trained successfully")

    # Step 5: Evaluate
    print("\n[5/5] Evaluating model...")
    metrics = model.evaluate(X_test, y_test)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Root Mean Squared Error (RMSE): ${metrics['rmse']:.2f}")
    print(f"Mean Absolute Error (MAE):     ${metrics['mae']:.2f}")
    print(f"R² Score:                       {metrics['r2']:.4f}")

    # Make sample predictions
    print("\n" + "=" * 60)
    print("SAMPLE PREDICTIONS (Last 5 days of test set)")
    print("=" * 60)

    predictions = model.predict(X_test.tail(5))
    actual = y_test.tail(5).values

    for i, (pred, act, date) in enumerate(zip(predictions, actual, X_test.tail(5).index)):
        error = abs(pred - act)
        error_pct = (error / act) * 100
        print(f"{date.strftime('%Y-%m-%d')}: Predicted ${pred:.2f} | Actual ${act:.2f} | Error ${error:.2f} ({error_pct:.2f}%)")

    # Feature importance
    print("\n" + "=" * 60)
    print("TOP 10 MOST IMPORTANT FEATURES")
    print("=" * 60)

    importance = model.get_feature_importance(list(X_train.columns))
    print(importance.head(10).to_string(index=False))

    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    print("1. Train all models:      cd src && python train.py")
    print("2. Make predictions:      cd src && python predict.py --model random_forest --future")
    print("3. Create visualizations: cd src && python visualize.py")
    print("\nSee README.md for more details!")
    print("=" * 60)


if __name__ == "__main__":
    main()
