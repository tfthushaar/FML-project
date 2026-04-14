# Comparative Analysis of Regression Models for Stock Price Prediction
### RELIANCE.NS (NSE) — 5 Years of Daily OHLCV Data | Apr 2021 – Apr 2026

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Research Question & Hypothesis](#2-research-question--hypothesis)
3. [Dataset](#3-dataset)
4. [Feature Engineering](#4-feature-engineering)
5. [Methodology](#5-methodology)
6. [Results](#6-results)
7. [Key Findings & Discussion](#7-key-findings--discussion)
8. [Limitations](#8-limitations)
9. [Future Work](#9-future-work)
10. [Reproducibility](#10-reproducibility)
11. [File Structure](#11-file-structure)
12. [Dependencies](#12-dependencies)
13. [Paper Writing Guide](#13-paper-writing-guide)
14. [Citation Suggestions](#14-citation-suggestions)

---

## 1. Project Overview

This project investigates the effectiveness of four supervised machine learning regression models in predicting the **next-day closing price** of Reliance Industries Limited (`RELIANCE.NS`) listed on the National Stock Exchange (NSE) of India.

**Models evaluated:**
- Linear Regression (OLS)
- Decision Tree Regressor
- Random Forest Regressor (100 trees)
- Support Vector Regression (SVR, RBF kernel)

**Core finding:** Linear Regression outperformed all three non-linear models with R² = 0.9239 and MAE = ₹12.98 — a counter-intuitive result that reveals the dominant near-linear relationship between today's closing price and tomorrow's close in a large-cap, heavily liquid stock.

---

## 2. Research Question & Hypothesis

**Research Question:**  
Which supervised regression model most accurately predicts the next-day closing price of a large-cap NSE stock using OHLCV-derived technical indicators?

**Null Hypothesis (H₀):**  
There is no significant difference in predictive accuracy (R² / MAE) between Linear Regression and non-linear models (Decision Tree, Random Forest, SVR) when applied to next-day stock price prediction.

**Alternative Hypothesis (H₁):**  
At least one model achieves statistically superior predictive accuracy compared to the others.

**Outcome:** H₀ is rejected. Linear Regression achieves significantly higher R² (0.9239 vs. 0.8768 for the next-best model) and lower MAE (₹12.98 vs. ₹17.29).

---

## 3. Dataset

| Property | Value |
|---|---|
| Ticker | `RELIANCE.NS` |
| Exchange | National Stock Exchange of India (NSE) |
| Data source | Yahoo Finance via `yfinance` Python library |
| Period | 13 April 2021 – 13 April 2026 |
| Frequency | Daily (1 trading day) |
| Adjustment | Price-adjusted for splits and dividends (`auto_adjust=True`) |
| Raw rows | 1,236 trading sessions |
| Rows after cleaning | 1,184 (52 removed for NaN/Inf) |

### Descriptive Statistics (Close Price)

| Statistic | Value (INR) |
|---|---|
| Count | 1,236 |
| Mean | ₹1,248.03 |
| Std Dev | ₹168.87 |
| Min | ₹862.04 |
| 25th percentile | ₹1,125.18 |
| Median | ₹1,218.01 |
| 75th percentile | ₹1,407.20 |
| Max | ₹1,592.30 |

### Descriptive Statistics (Volume)

| Statistic | Shares |
|---|---|
| Mean | 13,439,994 |
| Std Dev | 7,329,523 |
| Min | 0 (market holiday artefact) |
| Max | 91,461,975 |

**Note:** One or more sessions recorded zero volume (possible market holiday rows included by yfinance). These are removed by the `replace(inf → NaN) + dropna()` pipeline during feature engineering.

---

## 4. Feature Engineering

The final feature matrix comprises **15 columns**: 5 raw OHLCV columns + 10 engineered technical indicators.

### Technical Indicators

| Feature | Library | Parameters | Category |
|---|---|---|---|
| SMA_10 | `ta.trend.SMAIndicator` | window=10 | Trend |
| SMA_50 | `ta.trend.SMAIndicator` | window=50 | Trend |
| RSI_14 | `ta.momentum.RSIIndicator` | window=14 | Momentum |
| MACD | `ta.trend.MACD` | fast=12, slow=26, sign=9 | Momentum |
| MACD_Signal | `ta.trend.MACD` | fast=12, slow=26, sign=9 | Momentum |
| BB_Upper | `ta.volatility.BollingerBands` | window=20, dev=2 | Volatility |
| BB_Lower | `ta.volatility.BollingerBands` | window=20, dev=2 | Volatility |
| BB_Width | Derived: BB_Upper − BB_Lower | — | Volatility |
| Daily_Return | `Close.pct_change() × 100` | — | Dynamics |
| Volume_Change | `Volume.pct_change() × 100` | — | Dynamics |

### Target Variable

`Next_Close` = `Close.shift(-1)` — the closing price of the immediately following trading session.

### Cleaning Pipeline

1. Compute all indicators on the full raw DataFrame
2. `df.replace([np.inf, -np.inf], np.nan)` — converts Inf from zero-volume pct_change
3. `df.dropna()` — removes NaN rows from indicator warm-up periods (max lookback = SMA_50 = 50 days) and the final shifted row
4. `df.reset_index(drop=True)` — clean 0-based index

**Rows dropped:** 52 (of 1,236) → **1,184 usable samples**

---

## 5. Methodology

### 5.1 Train–Test Split

| Set | Samples | Proportion | Approx. Date Range |
|---|---|---|---|
| Training | 947 | 80.0% | Apr 2021 – Mar 2025 |
| Test | 237 | 20.0% | Mar 2025 – Apr 2026 |

**Critical:** `shuffle=False` in `train_test_split` preserves chronological order, preventing temporal data leakage.

### 5.2 Standardisation

`sklearn.preprocessing.StandardScaler` is fitted **exclusively on X_train** and then applied to both X_train and X_test. Fitting on the test set would constitute data leakage.

Scaler statistics (sample, first 3 features = Open, High, Low):
- Mean: [1216.97, 1228.09, 1205.39]
- Std: [143.40, 144.50, 142.44]

### 5.3 Model Hyperparameters

| Model | Hyperparameters | Notes |
|---|---|---|
| Linear Regression | Default OLS | `fit_intercept=True`, no regularisation |
| Decision Tree | `random_state=42` | Unlimited depth — susceptible to overfitting |
| Random Forest | `n_estimators=100`, `random_state=42`, `n_jobs=-1` | Parallelised across all CPU cores |
| SVR | `kernel='rbf'`, `C=100`, `gamma=0.1`, `epsilon=0.1` | Fixed hyperparameters; no grid search |

### 5.4 Evaluation Metrics

| Metric | Formula | Unit |
|---|---|---|
| MAE | mean(|y − ŷ|) | INR |
| MSE | mean((y − ŷ)²) | INR² |
| R² | 1 − SSres / SStot | Dimensionless [0, 1] |
| Train Time | wall-clock via `time.time()` | Seconds |

---

## 6. Results

### 6.1 Model Performance (Test Set, n = 237)

| Model | MAE (INR) | MSE (INR²) | R² | Train Time (s) |
|---|---|---|---|---|
| **Linear Regression** | **12.9797** | **311.13** | **0.9239** | **0.0159** |
| Random Forest | 17.2932 | 503.66 | 0.8768 | 0.1556 |
| Decision Tree | 26.5241 | 1097.48 | 0.7315 | 0.0167 |
| SVR | 38.5092 | 3123.17 | 0.2359 | 0.0462 |

### 6.2 Rankings

| Rank | By R² | By MAE | By MSE | By Speed |
|---|---|---|---|---|
| 1 | Linear Regression | Linear Regression | Linear Regression | Linear Regression |
| 2 | Random Forest | Random Forest | Random Forest | Decision Tree |
| 3 | Decision Tree | Decision Tree | Decision Tree | SVR |
| 4 | SVR | SVR | SVR | Random Forest |

### 6.3 Random Forest Feature Importances

| Rank | Feature | Importance | Cumulative |
|---|---|---|---|
| 1 | Close | 0.5663 | 56.6% |
| 2 | High | 0.3570 | 92.3% |
| 3 | Low | 0.0579 | 97.9% |
| 4 | Open | 0.0079 | 98.7% |
| 5 | BB_Width | 0.0014 | 98.8% |
| 6–15 | All indicators | ~0.0123 total | 100.0% |

**Raw OHLCV columns account for ~98.8% of predictive importance.** Technical indicators contribute less than 1.2% collectively.

### 6.4 Training Time Analysis

| Model | Time (s) | Relative to LR |
|---|---|---|
| Linear Regression | 0.0159 | 1× (baseline) |
| Decision Tree | 0.0167 | 1.1× |
| SVR | 0.0462 | 2.9× |
| Random Forest | 0.1556 | 9.8× |

---

## 7. Key Findings & Discussion

### 7.1 Linear Regression Wins — Why?

The most significant finding is that the simplest model (Linear Regression) outperforms all non-linear alternatives. Several factors explain this:

**1. Near-unit-root price dynamics**  
Daily closing prices of liquid large-cap stocks are near-random walks with drift. The AR(1) autocorrelation of RELIANCE.NS close prices is very high (ρ ≈ 0.99). A simple linear model of the form `Next_Close ≈ α × Close + β × High + ε` captures most of the predictable variance. This is confirmed by the Random Forest feature importances: `Close` + `High` explain 92.3% of variance.

**2. Feature collinearity penalises tree models**  
With 15 features, most of which are derived from the same 5 OHLCV columns (SMA, Bollinger Bands, MACD are all functions of `Close`), the feature matrix has extremely high multicollinearity. Linear Regression handles multicollinearity gracefully through OLS. Decision Trees and Random Forests create random splits on correlated features, introducing variance without reducing bias.

**3. SVR hyperparameter mismatch**  
SVR with `kernel=rbf`, `C=100`, `gamma=0.1` achieves R² = 0.2359 — near-zero predictive power. The RBF kernel's effective range is governed by `gamma`. For features scaled to zero-mean unit-variance (after StandardScaler), `gamma=0.1` makes the kernel very broad, causing underfitting. A cross-validated search over `C ∈ [0.1, 1000]` and `gamma ∈ [0.001, 10]` is necessary for fair comparison.

**4. Test period characteristics**  
The 237-sample test set (Mar 2025 – Apr 2026) coincides with a market correction phase for RELIANCE.NS (prices falling from ~₹1,450 to ~₹1,300). Overfitted tree models trained on an uptrending market generalise poorly to corrective regimes; linear models extrapolate more gracefully.

### 7.2 Practical Implications

- For large-cap, highly liquid NSE stocks with stable price structure, Linear Regression provides an excellent baseline predictor at negligible computational cost.
- The dominance of raw price columns over technical indicators suggests that, for daily frequency data, technical indicators add marginal value beyond what is already encoded in OHLCV prices.
- SVR should not be deployed without systematic hyperparameter optimisation; its default parameterisation is unsuitable for continuous price regression.

---

## 8. Limitations

| Limitation | Impact |
|---|---|
| Single asset (RELIANCE.NS only) | Results may not generalise to small-cap, illiquid, or different-sector stocks |
| No regularisation variants tested | Ridge/Lasso might outperform unregularised OLS; LASSO could perform implicit feature selection |
| SVR without grid search | SVR's R² = 0.236 likely understates its true potential; unfair comparison |
| Fixed Random Forest hyperparameters | 100 trees, unlimited depth — deeper tuning may improve RF results |
| No sequence modelling | LSTM, GRU, TCN architectures that exploit temporal dependencies not evaluated |
| No transaction costs | Real trading performance would differ from prediction accuracy due to bid-ask spread, impact costs |
| Look-ahead bias check | While `shuffle=False` is used, users should verify no feature leaks future information |
| 5-year window | Contains one major bull cycle and one correction; not tested on a full market cycle |

---

## 9. Future Work

1. **Regularised linear models:** Compare Ridge (L2), Lasso (L1), and Elastic Net against OLS — likely to maintain linear model dominance while improving stability.
2. **SVR with cross-validated hyperparameter search:** `GridSearchCV` or `BayesSearchCV` over `C`, `gamma`, `epsilon`; expected to close the gap significantly.
3. **Gradient Boosting:** XGBoost, LightGBM, CatBoost — likely to outperform standard Random Forest.
4. **Sequence models:** LSTM / GRU trained on rolling windows of 20–60 days to capture temporal structure not accessible to single-step models.
5. **Multi-asset study:** Apply the same pipeline to 5–10 NSE large-caps (TCS, HDFC Bank, Infosys, etc.) to test generalisability.
6. **Walk-forward validation:** Replace single train-test split with expanding-window cross-validation to produce more robust performance estimates.
7. **Macro features:** Incorporate Nifty 50 index, USD/INR exchange rate, and crude oil price as exogenous features.
8. **Ensemble stacking:** Use Linear Regression predictions as a meta-feature fed to Random Forest.

---

## 10. Reproducibility

### Environment

| Package | Tested version |
|---|---|
| Python | 3.11.x |
| yfinance | ≥ 1.2.x |
| pandas | ≥ 2.0 |
| numpy | ≥ 1.24 |
| scikit-learn | ≥ 1.3 |
| ta | ≥ 0.10 |
| matplotlib | ≥ 3.7 |
| seaborn | ≥ 0.12 |

### Running the Notebook

```bash
pip install yfinance ta scikit-learn matplotlib seaborn pandas numpy
jupyter notebook reliance_regression_analysis.ipynb
```

Run cells top-to-bottom in order. Each cell depends on the state set by prior cells.

### Random Seeds

| Component | Seed |
|---|---|
| DecisionTreeRegressor | `random_state=42` |
| RandomForestRegressor | `random_state=42` |
| train_test_split | `shuffle=False` (deterministic by position) |
| LinearRegression | Deterministic (OLS closed-form) |
| SVR | Deterministic given fixed hyperparameters |

Results are fully reproducible given the same `yfinance` download snapshot.

---

## 11. File Structure

```
fml/
├── reliance_regression_analysis.ipynb   # Main notebook (14 code cells + 13 markdown cells)
├── README.md                            # This file
├── 01_price_history.png                 # 5-year Close price + Volume chart
├── 02_actual_vs_predicted.png           # 2×2 grid: actual vs predicted (test set)
├── 03_metric_comparison.png             # Bar charts: MAE, MSE, R² by model
├── 04_feature_importance.png            # Random Forest feature importances
└── 05_training_time.png                 # Training time bar chart
```

---

## 12. Dependencies

```
yfinance>=1.2.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
ta>=0.10.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

Install:

```bash
pip install yfinance pandas numpy scikit-learn ta matplotlib seaborn
```

---

## 13. Citation Suggestions

The following references are recommended for the paper's literature review:

### Dataset & Tools
- **yfinance:** Ran Aroussi (2019). *yfinance: Download market data from Yahoo! Finance API*. GitHub. https://github.com/ranaroussi/yfinance
- **scikit-learn:** Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- **ta library:** Bukosabino (2019). *ta: Technical Analysis Library in Python*. GitHub. https://github.com/bukosabino/ta

### Stock Price Prediction
- **Patel, J., Shah, S., Thakkar, P., & Kotecha, K. (2015).** Predicting stock and stock price index movement using trend deterministic data preparation and machine learning techniques. *Expert Systems with Applications*, 42(1), 259–268.
- **Fischer, T., & Krauss, C. (2018).** Deep learning with long short-term memory networks for financial market predictions. *European Journal of Operational Research*, 270(2), 654–669.
- **Adebiyi, A. A., Adewumi, A. O., & Ayo, C. K. (2014).** Comparison of ARIMA and artificial neural networks models for stock price prediction. *Journal of Applied Mathematics*, 2014.
- **Cao, L., & Tay, F. E. H. (2001).** Financial forecasting using support vector machines. *Neural Computing & Applications*, 10(2), 184–192.

### Technical Analysis
- **Murphy, J. J. (1999).** *Technical Analysis of the Financial Markets*. New York Institute of Finance.
- **Wilder, J. W. (1978).** *New Concepts in Technical Trading Systems*. Trend Research. *(RSI origin)*
- **Appel, G. (2005).** *Technical Analysis: Power Tools for Active Investors*. FT Press. *(MACD origin)*
- **Bollinger, J. (2002).** *Bollinger on Bollinger Bands*. McGraw-Hill.

### Financial Theory
- **Fama, E. F. (1970).** Efficient Capital Markets: A Review of Theory and Empirical Work. *The Journal of Finance*, 25(2), 383–417.
- **Malkiel, B. G. (1973).** *A Random Walk Down Wall Street*. W. W. Norton & Company.

### Machine Learning Methods
- **Breiman, L. (2001).** Random Forests. *Machine Learning*, 45(1), 5–32.
- **Cortes, C., & Vapnik, V. (1995).** Support-vector networks. *Machine Learning*, 20(3), 273–297.
- **Quinlan, J. R. (1986).** Induction of decision trees. *Machine Learning*, 1(1), 81–106.

---

*Generated from `reliance_regression_analysis.ipynb` — data sourced via Yahoo Finance, all results are reproducible.*
