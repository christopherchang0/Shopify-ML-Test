"""
Configuration settings for the Shopify Stock Prediction Model
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_FILE = os.path.join(DATA_DIR, 'shopify_stock_data.csv')

# Model parameters
TRAIN_TEST_SPLIT = 0.8
RANDOM_STATE = 42
PREDICTION_DAYS = 60  # Number of days to use for prediction

# Features to use
TARGET_COLUMN = 'Close'
DATE_COLUMN = 'Date'

# Model types to train
MODELS_TO_TRAIN = ['linear_regression', 'random_forest', 'gradient_boosting', 'lstm']

# Hyperparameters
RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 10,
    'random_state': RANDOM_STATE
}

GRADIENT_BOOSTING_PARAMS = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 5,
    'random_state': RANDOM_STATE
}

LSTM_PARAMS = {
    'epochs': 50,
    'batch_size': 32,
    'lstm_units': 50,
    'dropout': 0.2
}
