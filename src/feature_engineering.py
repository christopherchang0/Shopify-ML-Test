"""
Feature engineering for stock price prediction
"""
import pandas as pd
import numpy as np


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators as features

    Args:
        df: Input DataFrame with OHLCV data

    Returns:
        DataFrame with additional technical indicator features
    """
    df_features = df.copy()

    # Simple Moving Averages
    if 'Close' in df.columns:
        df_features['SMA_5'] = df['Close'].rolling(window=5).mean()
        df_features['SMA_10'] = df['Close'].rolling(window=10).mean()
        df_features['SMA_20'] = df['Close'].rolling(window=20).mean()
        df_features['SMA_50'] = df['Close'].rolling(window=50).mean()

        # Exponential Moving Averages
        df_features['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
        df_features['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()

        # MACD (Moving Average Convergence Divergence)
        df_features['MACD'] = df_features['EMA_12'] - df_features['EMA_26']
        df_features['MACD_Signal'] = df_features['MACD'].ewm(span=9, adjust=False).mean()
        df_features['MACD_Hist'] = df_features['MACD'] - df_features['MACD_Signal']

        # RSI (Relative Strength Index)
        df_features['RSI'] = calculate_rsi(df['Close'])

        # Price Rate of Change
        df_features['ROC'] = df['Close'].pct_change(periods=10)

    # Bollinger Bands
    if 'Close' in df.columns:
        df_features['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df_features['BB_Upper'] = df_features['BB_Middle'] + (bb_std * 2)
        df_features['BB_Lower'] = df_features['BB_Middle'] - (bb_std * 2)
        df_features['BB_Width'] = df_features['BB_Upper'] - df_features['BB_Lower']

    # Volume indicators
    if 'Volume' in df.columns:
        df_features['Volume_SMA_5'] = df['Volume'].rolling(window=5).mean()
        df_features['Volume_SMA_20'] = df['Volume'].rolling(window=20).mean()

    # Price change features
    if 'Close' in df.columns:
        df_features['Daily_Return'] = df['Close'].pct_change()
        df_features['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))

    # High-Low spread
    if 'High' in df.columns and 'Low' in df.columns:
        df_features['HL_Spread'] = df['High'] - df['Low']
        df_features['HL_Ratio'] = df['High'] / df['Low']

    # Open-Close spread
    if 'Open' in df.columns and 'Close' in df.columns:
        df_features['OC_Spread'] = df['Close'] - df['Open']

    # Volatility (rolling standard deviation of returns)
    if 'Close' in df.columns:
        df_features['Volatility_5'] = df['Close'].pct_change().rolling(window=5).std()
        df_features['Volatility_20'] = df['Close'].pct_change().rolling(window=20).std()

    # Lag features (previous days' close prices)
    if 'Close' in df.columns:
        for i in [1, 2, 3, 5, 7]:
            df_features[f'Close_Lag_{i}'] = df['Close'].shift(i)

    # Drop NaN values created by rolling windows
    df_features = df_features.dropna()

    return df_features


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index

    Args:
        prices: Series of prices
        period: RSI period (default 14)

    Returns:
        RSI values
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))

    return rsi


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based features

    Args:
        df: DataFrame with DatetimeIndex

    Returns:
        DataFrame with time features
    """
    df_time = df.copy()

    if isinstance(df_time.index, pd.DatetimeIndex):
        df_time['Day_of_Week'] = df_time.index.dayofweek
        df_time['Month'] = df_time.index.month
        df_time['Quarter'] = df_time.index.quarter
        df_time['Year'] = df_time.index.year
        df_time['Day_of_Month'] = df_time.index.day
        df_time['Week_of_Year'] = df_time.index.isocalendar().week

    return df_time
