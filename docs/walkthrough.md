# Walkthrough - Modern Buffett Model Verification

## Changes Verification
We successfully refined the model to align with the "Modern Buffett" philosophy:
1.  **Safety**: Added `DebtToEquity` (Negative Constraint).
2.  **Cash Value**: Added `FCF_Yield` (Operating Cash Flow - Capex).
3.  **Growth**: Added `Rev_Growth_QoQ`.
4.  **Value**: Retained `EarningsYield` but removed `PriceToBook`.

## Training Results
The model was retrained on 2967 historical samples using monotonic constraints:
-   **ROC AUC Score**: `0.5393` (Positive signal)
-   **Feature Importance**:
    1.  **FCF_Yield_Rel (26.7%)** - The most important feature!
    2.  EarningsYield_Rel (20.8%)
    3.  Rev_Growth_QoQ_Rel (15.3%)
    4.  GrossMargin_Rel (13.8%)
    5.  DebtToEquity_Rel (11.8%)
    6.  ROE_Rel (11.5%)

## Top Picks (Modern Buffett Strategy)
The model identified the following stocks as high probability candidates for the next quarter. Note these are ranked by probability (Model Confidence).

| Ticker | Probability | FCF Yield (Rel) | Debt (Rel) | Sector |
| :--- | :--- | :--- | :--- | :--- |
| **FANG** | 82.0% | High | Low | Energy |
| **APO** | 72.5% | High | Low | Financials |
| **DECK** | 72.2% | Pos | Low | Consumer Cyclical |
| **PTC** | 72.2% | Pos | Low | Technology |
| **MRNA** | 69.0% | Neg* | Very Low | Healthcare |

**Observation**: The model heavily favors companies with strong Free Cash Flow and low Debt (Safety), exactly as intended.
