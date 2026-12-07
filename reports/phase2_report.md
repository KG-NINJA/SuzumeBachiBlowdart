# Phase 2 - Complete Pipeline Report

**Execution Date:** Mon Dec  7 14:21:39 UTC 2026

## Pipeline Status
- ✅ Feature Analysis
- ✅ XGBoost Tuning
- ✅ Model Retraining
- ✅ Backtest Validation

## Execution Logs

### Step 1 - Feature Analysis
```

======================================================================
Feature Analysis Complete
======================================================================

Analyzed tickers: 10/10

Top 10 Most Important Features Across All Tickers:
feature
DailyReturn_lag1       0.034781
Volume                 0.034349
CloseOpenRatio_lag1    0.032811
OBV                    0.032683
ROC_5                  0.032166
MACD                   0.030203
Plus_DI                0.029803
VROC                   0.029404
Stoch_K                0.029161
ATR_Percent            0.028806
ATR                    0.028349
Momentum               0.028328
EMA_Distance_10_50     0.027194
HighLowRatio_lag1      0.027149
Low                    0.026214
ROC10                  0.026119
Open                   0.025947
High                   0.025895
Momentum_10            0.025676
ADX                    0.025616
Name: importance, dtype: float64
```

### Step 2 - XGBoost Tuning
```
    Train/validation/test: (80, 71) / (20, 71) / (25, 71)
    Starting time-series grid search...
    ✓ Best params: {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 3, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 85}
    ✓ CV Score: 0.6167
    ✓ Train/validation/test: 0.8625 / 0.6000 / 0.3600
    ✓ Overfitting gap: +0.5025

======================================================================
TUNING RESULTS SUMMARY
======================================================================
  ticker                                                                                                                                                         best_params  best_cv_score  train_accuracy  validation_accuracy  test_accuracy  overfitting_gap  improvement
0   NVDA  {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 5, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 65}       0.600000          0.7500                 0.65           0.40           0.3500        -0.20
1   AAPL  {'colsample_bytree': 0.8, 'learning_rate': 0.05, 'max_depth': 3, 'min_child_weight': 5, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 35}       0.533333          0.7500                 0.55           0.60           0.1500         0.00
2   MSFT  {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 5, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 29}       0.416667          0.8000                 0.50           0.44           0.3600        -0.16
3  GOOGL   {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 5, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 4}       0.516667          0.6500                 0.45           0.52           0.1300        -0.08
4   AMZN  {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 3, 'reg_alpha': 0.1, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 12}       0.516667          0.7875                 0.65           0.48           0.3075        -0.12
5   META   {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 3, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 7}       0.550000          0.8000                 0.55           0.56           0.2400        -0.04
6   TSLA  {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 3, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 27}       0.483333          0.8500                 0.55           0.60           0.2500         0.00
7    AMD   {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 5, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 7}       0.600000          0.7750                 0.50           0.60           0.1750         0.00
8   NFLX   {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 5, 'reg_alpha': 0.1, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 2}       0.516667          0.5750                 0.40           0.40           0.1750        -0.20
9    QQQ  {'colsample_bytree': 0.8, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 3, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'subsample': 0.8, 'n_estimators': 85}       0.616667          0.8625                 0.60           0.36           0.5025        -0.24

Average Test Accuracy: 0.4960
Average Overfitting Gap: +0.2640

✅ Results saved to tuning_results/

======================================================================
XGBoost Tuning Complete
======================================================================
```

### Step 3 - Model Retraining
```
    ✓ ADX
    ✓ RSI & Divergence
    ✓ MACD
    ✓ Volume Features
    ✓ Volatility Features
    ✓ Momentum Features
    ✓ Trend Features
  [Features] Total features: 74
  [FEATURES] Advanced features added successfully
  [FEATURES] Total features: 74
  [FEATURES] Final dataset: 126 rows × 74 columns
  成功 | Regime: CHOPPY | Hybrid Acc: 0.5269

======================================================================
宗叡最終版 訓練結果
======================================================================
ticker  status regime  accuracy
  NVDA SUCCESS CHOPPY    0.5923
  AAPL SUCCESS CHOPPY    0.5500
  MSFT SUCCESS CHOPPY    0.6000
 GOOGL SUCCESS CHOPPY    0.5654
  AMZN SUCCESS CHOPPY    0.5269
  META SUCCESS CHOPPY    0.3885
  TSLA SUCCESS CHOPPY    0.5308
   AMD SUCCESS CHOPPY    0.5769
  NFLX SUCCESS CHOPPY    0.3846
   QQQ SUCCESS CHOPPY    0.5269

結果保存完了 → retraining_results.csv / json
次は本物の性能が見える。
```

### Step 4 - Backtest Validation
```
======================================================================
Phase 3: Backtest & Validation
======================================================================

[1/4] Loading predictions with Phase 2 data...
  ✓ Loaded 10 predictions

[2/4] Simulating trades...
  ✓ Simulated 10 trades

[3/4] Calculating metrics...
  ✓ Best trades: 0
  ✓ Good trades: 4
  ✓ Fair trades: 6
  ✓ Poor trades: 0

[4/4] Generating reports...
  ✓ Saved: backtest_results/backtest_report.json
  ✓ Saved: backtest_results/backtest_report.md
  ✓ Saved: backtest_results/trades.json

======================================================================
Phase 3 Backtest Complete
======================================================================

Trade Quality:
  Best:  0
  Good:  4
  Fair:  6
  Poor:  0
```

---
_Report generated automatically by GitHub Actions_
