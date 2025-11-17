# Shopify Stock Price Prediction ML Model

A comprehensive machine learning project for predicting Shopify stock prices using multiple algorithms including Linear Regression, Random Forest, Gradient Boosting, and LSTM neural networks.

## Features

- **Multiple ML Models**: Compare performance across different algorithms
  - Linear Regression
  - Random Forest
  - Gradient Boosting
  - LSTM (Long Short-Term Memory) Neural Network

- **Advanced Feature Engineering**:
  - Technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands)
  - Volume-based features
  - Price momentum and volatility metrics
  - Lag features for time series analysis

- **Comprehensive Analysis**:
  - Model performance comparison
  - Feature importance analysis
  - Visual analytics and reporting
  - Future price predictions

## Project Structure

```
Shopify-ML-Test/
├── data/                      # Dataset directory
│   ├── README.md             # Dataset download instructions
│   └── shopify_stock_data.csv (place downloaded data here)
├── src/                       # Source code
│   ├── config.py             # Configuration settings
│   ├── data_preprocessing.py # Data loading and preprocessing
│   ├── feature_engineering.py # Feature creation
│   ├── models.py             # ML model implementations
│   ├── train.py              # Training script
│   ├── predict.py            # Prediction script
│   └── visualize.py          # Visualization utilities
├── models/                    # Saved trained models
├── visualizations/           # Generated plots and charts
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd Shopify-ML-Test
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset Setup

1. Download the Shopify stock dataset from Kaggle:
   https://www.kaggle.com/datasets/umerhaddii/shopify-stock-data-2025

2. Place the downloaded CSV file in the `data/` directory

3. Rename it to `shopify_stock_data.csv` (or update the filename in `src/config.py`)

## Usage

### 1. Train Models

Train all models with feature engineering:
```bash
cd src
python train.py
```

Train without LSTM (faster):
```bash
python train.py --no-lstm
```

Train without feature engineering:
```bash
python train.py --no-features
```

### 2. Make Predictions

Predict on test set using Random Forest:
```bash
python predict.py --model random_forest
```

Predict future prices (next 7 days):
```bash
python predict.py --model random_forest --future --days 7
```

Available models:
- `linear_regression`
- `random_forest`
- `gradient_boosting`
- `lstm`

### 3. Create Visualizations

Generate all visualizations:
```bash
python visualize.py
```

Specify output directory:
```bash
python visualize.py --output-dir my_visualizations
```

## Model Performance

The models are evaluated using:
- **RMSE** (Root Mean Squared Error): Lower is better
- **MAE** (Mean Absolute Error): Average prediction error
- **R²** (R-squared): Proportion of variance explained (closer to 1 is better)

After training, you'll see a comparison table showing performance metrics for each model.

## Configuration

Edit `src/config.py` to customize:
- Train/test split ratio
- Model hyperparameters
- Feature engineering options
- Prediction window size
- File paths

## Key Features Explained

### Technical Indicators
- **SMA/EMA**: Moving averages to identify trends
- **MACD**: Momentum indicator for trend direction
- **RSI**: Relative strength for overbought/oversold conditions
- **Bollinger Bands**: Volatility and price level indicators

### Time Series Features
- **Lag Features**: Previous days' prices
- **Rolling Statistics**: Volatility and momentum
- **Sequence Learning**: LSTM uses 60-day sequences for prediction

## Output Files

After running the scripts, you'll find:
- `models/*.pkl`: Trained model files
- `models/*_test_predictions.csv`: Predictions on test set
- `models/*_future_predictions.csv`: Future price predictions
- `visualizations/*.png`: Generated plots and charts

## Tips for Best Results

1. **Data Quality**: Ensure your dataset is complete and clean
2. **Feature Engineering**: Enable all features for better accuracy
3. **Model Selection**: Random Forest and Gradient Boosting typically perform best
4. **LSTM**: Requires more data and computational resources but can capture complex patterns
5. **Hyperparameter Tuning**: Adjust parameters in `config.py` for your specific use case

## Requirements

- Python 3.7+
- See `requirements.txt` for package dependencies
- TensorFlow is optional (only needed for LSTM model)

## Troubleshooting

**Issue**: "File not found" error when training
- **Solution**: Make sure you've downloaded the dataset and placed it in `data/shopify_stock_data.csv`

**Issue**: LSTM model fails
- **Solution**: Install TensorFlow: `pip install tensorflow`

**Issue**: Memory errors
- **Solution**: Try training without LSTM (`--no-lstm`) or reduce the dataset size

## Future Improvements

- [ ] Add more sophisticated ensemble methods
- [ ] Implement cross-validation
- [ ] Add real-time prediction capability
- [ ] Hyperparameter optimization (Grid/Random Search)
- [ ] Deploy as web API
- [ ] Add sentiment analysis from news/social media

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or issues, please open an issue on GitHub.
