"""
Data loading and preprocessing utilities
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple
import config


def load_data(filepath: str = config.DATA_FILE) -> pd.DataFrame:
    """
    Load the Shopify stock data from CSV file

    Args:
        filepath: Path to the CSV file

    Returns:
        DataFrame with loaded data
    """
    df = pd.read_csv(filepath)

    # Convert date column to datetime
    if config.DATE_COLUMN in df.columns:
        df[config.DATE_COLUMN] = pd.to_datetime(df[config.DATE_COLUMN])
        df = df.sort_values(config.DATE_COLUMN)
        df = df.set_index(config.DATE_COLUMN)

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the data by handling missing values and outliers

    Args:
        df: Input DataFrame

    Returns:
        Cleaned DataFrame
    """
    # Make a copy to avoid modifying original
    df_clean = df.copy()

    # Handle missing values
    df_clean = df_clean.fillna(method='ffill')  # Forward fill
    df_clean = df_clean.fillna(method='bfill')  # Backward fill for any remaining

    # Remove any remaining NaN rows
    df_clean = df_clean.dropna()

    return df_clean


def create_sequences(data: np.ndarray, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sequences for time series prediction

    Args:
        data: Input data array
        seq_length: Length of each sequence

    Returns:
        Tuple of (X, y) where X contains sequences and y contains targets
    """
    X, y = [], []

    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])

    return np.array(X), np.array(y)


def prepare_data(df: pd.DataFrame,
                 train_size: float = config.TRAIN_TEST_SPLIT) -> dict:
    """
    Prepare data for training by splitting and scaling

    Args:
        df: Input DataFrame
        train_size: Proportion of data to use for training

    Returns:
        Dictionary containing train/test splits and scaler
    """
    # Clean the data
    df_clean = clean_data(df)

    # Select numeric columns only
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    df_numeric = df_clean[numeric_cols]

    # Split into train and test
    train_size_idx = int(len(df_numeric) * train_size)
    train_data = df_numeric[:train_size_idx]
    test_data = df_numeric[train_size_idx:]

    # Scale the data
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_data)
    test_scaled = scaler.transform(test_data)

    return {
        'train': train_data,
        'test': test_data,
        'train_scaled': train_scaled,
        'test_scaled': test_scaled,
        'scaler': scaler,
        'feature_names': numeric_cols
    }


def prepare_sequences(data_dict: dict,
                      seq_length: int = config.PREDICTION_DAYS) -> dict:
    """
    Prepare sequences for LSTM model

    Args:
        data_dict: Dictionary from prepare_data()
        seq_length: Number of days to use for prediction

    Returns:
        Dictionary with sequence data
    """
    # Create sequences for training data
    X_train, y_train = create_sequences(data_dict['train_scaled'], seq_length)
    X_test, y_test = create_sequences(data_dict['test_scaled'], seq_length)

    data_dict['X_train_seq'] = X_train
    data_dict['y_train_seq'] = y_train
    data_dict['X_test_seq'] = X_test
    data_dict['y_test_seq'] = y_test

    return data_dict
