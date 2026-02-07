# Implementation Plan - Modern Buffett Model Refinement

## Goal Description
Refine the Dynamic Quarterly Fundamental Model to align with a "Modern Buffett" investment philosophy. This involves shifting focus from purely valuation (P/B) to quality, safety, and growth (FCF, Debt, Revenue Growth).

## User Review Required
> [!IMPORTANT]
> We need to re-run the entire data pipeline (`loader` -> `features` -> `train`) because we added new data requirements (Cash Flow statements) that likely aren't in the cached parquet files.

## Proposed Changes
The following changes have already been applied to the code (verified):

### Data Loading (`quarterly_loader.py`)
- **Added**: Fetching `quarterly_cashflow` from yfinance.
- **Modified**: Merging Cash Flow data with Income Statement and Balance Sheet.

### Feature Engineering (`quarterly_features.py`)
- **New Features**:
    - `FCF` (Operating Cash Flow - |Capex|)
    - `FCF_Yield` (FCF / Market Cap)
    - `Rev_Growth_QoQ` (Quarter-over-Quarter Revenue Growth)
    - `DebtToEquity` (Total Debt / Equity)
- **Removed**: `PriceToBook` (P/B)
- **Normalization**: Added new features to Sector Normalization and Z-Score calculation.

### Model Training (`quarterly_train.py`)
- **Features Updated**: `['EarningsYield_Rel', 'FCF_Yield_Rel', 'ROE_Rel', 'DebtToEquity_Rel', 'Rev_Growth_QoQ_Rel', 'GrossMargin_Rel']`
- **Constraints Updated**:
    - Debt: Negative (-1)
    - FCF, Growth, Margin, ROE, Yield: Positive (+1)

## Verification Plan

### Automated Tests
1.  **Run Loader**: `python ml_relative_strength/quarterly_loader.py`
    - Verify it runs without error and saves `quarterly_raw.parquet`.
2.  **Run Features**: `python ml_relative_strength/quarterly_features.py`
    - Verify it computes the new columns and saves `quarterly_features.parquet`.
3.  **Run Training**: `python ml_relative_strength/quarterly_train.py`
    - Verify ROC AUC score is reasonable (aiming for > 0.55-0.60).
    - Inspection top predictions to ensure they make intuitive sense (High Quality/Cash Flow names).
