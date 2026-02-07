# ML Relative Strength (Modern Buffett Model)



## Usage

### 1. Feature Generation (`quarterly_features.py`)
Generates the feature set from raw data.
```bash
python quarterly_features.py
```

### 2. Backtest (`quarterly_backtest.py`)
Runs the walk-forward validation (2014-2024).
```bash
# Default (10% Stable Growth Filter)
python quarterly_backtest.py

# Custom Growth Threshold (e.g., 5%)
python quarterly_backtest.py --growth_threshold 0.05

# Test Mode (Quick run)
python quarterly_backtest.py --test_mode
```

### 3. Training & Prediction (`quarterly_train.py`)
Trains models on all available data and predicts for current candidates.
```bash
# Default (10% Stable Growth Filter)
python quarterly_train.py

# Custom Growth Threshold
python quarterly_train.py --growth_threshold 0.05
```

## Setup
1.  Ensure raw Parquet data is in `data/`.
2.  Install requirements:
    ```bash
    pip install pandas numpy xgboost scikit-learn matplotlib
    ```

## Project Structure
-   `quarterly_loader.py`: **Bulk Download** of Sharadar data (SF1/SEP) to Parquet.
-   `quarterly_features.py`: Computes Sector-Relative Z-Scores for FCF, Debt, Growth, etc.
-   `quarterly_train.py`: Trains Monotonic XGBoost model.
-   `data/`: Stores parquet datasets and CSV predictions.
-   `models/`: Stores the trained XGBoost model (`quarterly_model.json`).
-   `docs/`: detailed documentation.
