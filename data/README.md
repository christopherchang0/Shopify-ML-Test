# Dataset Instructions

## Download the Shopify Stock Dataset

1. Visit the Kaggle dataset page: https://www.kaggle.com/datasets/umerhaddii/shopify-stock-data-2025
2. Download the CSV file
3. Place the downloaded file in this `data/` directory
4. Rename it to `shopify_stock_data.csv` (or update the filename in the config)

## Expected Data Format

The model expects a CSV file with the following columns:
- Date: The trading date
- Open: Opening price
- High: Highest price of the day
- Low: Lowest price of the day
- Close: Closing price
- Volume: Trading volume
- (Any additional features will be automatically included)
