"""
ML Models for stock price prediction
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
import config


class StockPricePredictor:
    """Base class for stock price prediction models"""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self.is_fitted = False

    def train(self, X_train, y_train):
        """Train the model"""
        raise NotImplementedError

    def predict(self, X):
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)

    def evaluate(self, X, y):
        """Evaluate model performance"""
        predictions = self.predict(X)
        mse = mean_squared_error(y, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y, predictions)
        r2 = r2_score(y, predictions)

        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }

    def save_model(self, filepath: str = None):
        """Save model to disk"""
        if filepath is None:
            filepath = os.path.join(config.MODEL_DIR, f'{self.model_name}.pkl')

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str = None):
        """Load model from disk"""
        if filepath is None:
            filepath = os.path.join(config.MODEL_DIR, f'{self.model_name}.pkl')

        self.model = joblib.load(filepath)
        self.is_fitted = True
        print(f"Model loaded from {filepath}")


class LinearRegressionModel(StockPricePredictor):
    """Linear Regression model"""

    def __init__(self):
        super().__init__('linear_regression')
        self.model = LinearRegression()

    def train(self, X_train, y_train):
        """Train linear regression model"""
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self


class RandomForestModel(StockPricePredictor):
    """Random Forest model"""

    def __init__(self, **kwargs):
        super().__init__('random_forest')
        params = {**config.RANDOM_FOREST_PARAMS, **kwargs}
        self.model = RandomForestRegressor(**params)

    def train(self, X_train, y_train):
        """Train random forest model"""
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def get_feature_importance(self, feature_names):
        """Get feature importance"""
        if not self.is_fitted:
            raise ValueError("Model must be trained first")

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance_df


class GradientBoostingModel(StockPricePredictor):
    """Gradient Boosting model"""

    def __init__(self, **kwargs):
        super().__init__('gradient_boosting')
        params = {**config.GRADIENT_BOOSTING_PARAMS, **kwargs}
        self.model = GradientBoostingRegressor(**params)

    def train(self, X_train, y_train):
        """Train gradient boosting model"""
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def get_feature_importance(self, feature_names):
        """Get feature importance"""
        if not self.is_fitted:
            raise ValueError("Model must be trained first")

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance_df


class LSTMModel:
    """LSTM Neural Network for time series prediction"""

    def __init__(self, input_shape, **kwargs):
        self.model_name = 'lstm'
        self.model = None
        self.is_fitted = False
        self.input_shape = input_shape
        self.params = {**config.LSTM_PARAMS, **kwargs}
        self._build_model()

    def _build_model(self):
        """Build LSTM model architecture"""
        try:
            from tensorflow import keras
            from tensorflow.keras import layers

            model = keras.Sequential([
                layers.LSTM(self.params['lstm_units'],
                           return_sequences=True,
                           input_shape=self.input_shape),
                layers.Dropout(self.params['dropout']),
                layers.LSTM(self.params['lstm_units'], return_sequences=False),
                layers.Dropout(self.params['dropout']),
                layers.Dense(25),
                layers.Dense(self.input_shape[1])  # Output size matches input features
            ])

            model.compile(optimizer='adam', loss='mean_squared_error')
            self.model = model

        except ImportError:
            print("TensorFlow not installed. LSTM model not available.")
            print("Install with: pip install tensorflow")

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train LSTM model"""
        if self.model is None:
            raise ValueError("LSTM model not built. TensorFlow may not be installed.")

        validation_data = (X_val, y_val) if X_val is not None else None

        history = self.model.fit(
            X_train, y_train,
            epochs=self.params['epochs'],
            batch_size=self.params['batch_size'],
            validation_data=validation_data,
            verbose=1
        )

        self.is_fitted = True
        return history

    def predict(self, X):
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)

    def evaluate(self, X, y):
        """Evaluate model performance"""
        predictions = self.predict(X)
        mse = mean_squared_error(y, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y, predictions)
        r2 = r2_score(y, predictions)

        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }

    def save_model(self, filepath: str = None):
        """Save LSTM model"""
        if filepath is None:
            filepath = os.path.join(config.MODEL_DIR, f'{self.model_name}.h5')

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"LSTM model saved to {filepath}")

    def load_model(self, filepath: str = None):
        """Load LSTM model"""
        try:
            from tensorflow import keras

            if filepath is None:
                filepath = os.path.join(config.MODEL_DIR, f'{self.model_name}.h5')

            self.model = keras.models.load_model(filepath)
            self.is_fitted = True
            print(f"LSTM model loaded from {filepath}")

        except ImportError:
            print("TensorFlow not installed. Cannot load LSTM model.")
