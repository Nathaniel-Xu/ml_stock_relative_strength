# Modern Buffett Model: Technical Documentation

## 1. Executive Summary
The **Modern Buffett Model** is a machine learning classification system designed to predict the relative strength of **All US Equities** (not just S&P 500) over a quarterly horizon. It adapts the investment philosophy of Warren Buffett—focusing on **Quality, Safety, and Reasonable Valuation**—into a systematic quantitative framework.

Unlike traditional value factors (like P/B), this model prioritizes **Free Cash Flow (Owner Earnings)**, **Return on Capital**, **Financial Safety**, and **Institutional/Insider Support**.

---

## 2. Investment Philosophy
The model selects stocks that exhibit high probabilities of outperforming the market based on an expanded set of core pillars:

1.  **Earnings Power**: High Earnings Yield.
2.  **Owner Earnings**: Strong Free Cash Flow generation relative to price.
3.  **Capital Efficiency**: High Return on Equity (ROE).
4.  **Financial Safety**: Low Debt-to-Equity ratios.
5.  **Growth**: Positive Revenue Growth (Top-line momentum).
6.  **Moat**: High Gross Margins (Pricing Power).
7.  **Efficiency**: High Asset Turnover (Sales generation).
8.  **Shareholder Return**: High Buyback Yield (Cannibalizing shares).
9.  **Insider Confidence**: Net Buying by Directors/Officers (Skin in the game).
10. **Smart Money**: Increasing Institutional Sponsorship (Whale support).

---

## 3. Data Pipeline

### 3.1 Data Acquisition (`quarterly_loader.py`)
-   **Universe**: All US Equities (Sharadar), filtered by Market Cap.
-   **Source**: **Nasdaq Data Link (Sharadar)**.
-   **Frequency**: Quarterly Financials (SF1 Table) + Daily Prices (SEP Table).
-   **Method**: Bulk ingestion via `quarterly_loader.py` (chunked download to Parquet).

### 3.2 Feature Engineering (`quarterly_features.py`)
Raw financial data is processed into **Point-in-Time** features. Crucially, all features are **Sector-Neutralized** (Sector Relative Z-Scores) to allow comparison across diverse industries.

| Feature (Z-Score) | Logic / Formula | Hypothesis | Constraint |
| :--- | :--- | :--- | :--- |
| **`FCF_Yield_Rel`** | $\frac{\text{OCF} - |\text{Capex}|}{\text{Market Cap}}$ | Primary driver of value (Owner Earnings). | Positive (+) |
| **`EarningsYield_Rel`** | $\frac{\text{EPS}}{\text{Price}}$ | Traditional value metric. | Positive (+) |
| **`ROE_Rel`** | $\frac{\text{Net Income}}{\text{Equity}}$ | Quality / Efficiency. | Positive (+) |
| **`DebtToEquity_Rel`** | $\frac{\text{Total Debt}}{\text{Equity}}$ | Financial Risk / Safety. | Negative (-) |
| **`Rev_Growth_QoQ_Rel`** | $\frac{\text{Rev}_t}{\text{Rev}_{t-1}} - 1$ | Fundamental Momentum. | Positive (+) |
| **`GrossMargin_Rel`** | $\frac{\text{Gross Profit}}{\text{Revenue}}$ | Economic Moat / Pricing Power. | Positive (+) |
| **`AssetTurnover_Rel`** | $\frac{\text{Revenue}}{\text{Assets}}$ | Operational Efficiency. | Positive (+) |
| **`BuybackYield_Rel`** | $-\frac{\Delta \text{Shares}}{\text{Shares}}$ | Shareholder distributions. | Positive (+) |
| **`Insider_Buy_Rel_MC`** | $\frac{\text{Net Buying}}{\text{Market Cap}}$ | Information Asymmetry (Signal). | Positive (+) |
| **`Inst_Flow_Pct_Rel`** | $\Delta \text{Inst Holdings} \% $ | Supply/Demand Flow. | Positive (+) |
| **`Rev_Growth_YoY`** | $\frac{\text{Rev}_t}{\text{Rev}_{t-4}} - 1$ | 1-Year Growth (Stability Check). | Filter (Configurable) |

### 3.3 Pre-Selection Filter (Stable Growth)
Before the ML model sees any candidate, a strict **Configurable Growth Filter** is applied to ensure business quality and consistency.
-   **Criteria**: Revenue Growth > Threshold (YoY) for **EACH** of the last 3 years.
-   **Configuration**: User-defined via `--growth_threshold` (Default: 10%).
-   **Logic**: `(Growth_t > T) AND (Growth_t-1y > T) AND (Growth_t-2y > T)`
-   **Purpose**: Removes "melting ice cubes" and cyclical busts. Only companies with a proven 3-year track record of stable growth are eligible.

### 3.4 Target Label
-   **Horizon**: 3 Months (Quarterly).
-   **Metric**: Total Return.
-   **Label Definition**: **Top Quartile** (1) vs Others (0) within the *same* Reporting Month. This forces the model to pick winners for the specific market environment.

---

## 4. Model Architecture

### 4.1 Algorithm: Split Model Architecture
To account for the vastly different financial structures of companies at different maturity stages, the model is split into **4 Specialized XGBoost Models**:

1.  **Micro Cap** (< $500M)
2.  **Small Cap** ($500M - $2B)
3.  **Mid Cap** ($2B - $10B)
4.  **Large Cap** (> $10B)

Each model is trained independently on its specific cohort, allowing the feature interaction depths and trees to adapt to that specific market segment.

-   **Objective**: Binary Classification (`binary:logistic`).
-   **Eval Metric**: LogLoss / AUC (Optimized per cohort).

### 4.2 Monotonic Constraints
To enforce exact adherence to the investment philosophy and prevent overfitting to noise, **Monotonic Constraints** are applied. The model is *forced* to respect the economic logic:
-   **Higher FCF Yield** $\rightarrow$ Higher Probability (Always)
-   **Higher Debt** $\rightarrow$ Lower Probability (Always)
-   **Higher Asset Turnover** $\rightarrow$ Higher Probability (Always)
-   **Higher Buyback Yield** $\rightarrow$ Higher Probability (Always)
-   **Buying by Insiders** $\rightarrow$ Higher Probability (Always)
-   **Increasing Institutional Flow** $\rightarrow$ Higher Probability (Always)

Config: `monotone_constraints="(1, 1, 1, -1, 1, 1, 1, 1, 1, 1)"`.

### 4.3 Training Config
-   **Trees (`n_estimators`)**: 100
-   **Depth (`max_depth`)**: 4 (Shallow trees to prevent overfitting)
-   **Learning Rate (`eta`)**: 0.05
-   **Class Weight**: `scale_pos_weight=3` (To handle class imbalance ~25% positive).

---

## 5. Performance & Interpretation

### 5.1 Validation
-   **Method**: Time-Series Split (Training on past, Validating on immediate future).
-   **Typical ROC AUC**: ~0.54 - 0.60 (Relatively low signal-to-noise ratio is typical for financial markets; >0.53 is actionable).

### 5.2 Feature Importance (Empirical)
In the latest retraining (Dec 2025):
1.  **FCF Yield** (~27%): Dominant driver.
2.  **Earnings Yield** (~21%): Secondary value driver.
3.  **Revenue Growth** (~15%): Growth matters.

### 5.3 Application
The model outputs a **Probability Score** (0-1).
-   **Output File**: `data/quarterly_predictions_clean.csv` (Simplified view).
-   **Strategy**: Long the Top 20 stocks with the highest probability in each Market Cap category.
-   **Rebalance**: Quarterly.
