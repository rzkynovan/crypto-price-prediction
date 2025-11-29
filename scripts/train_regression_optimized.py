"""
PHASE 1 - WEEK 1: OPTIMIZED REGRESSION MODEL (FIXED)
=====================================================
Target: Predict exact % return (for position sizing)
Model: XGBoost with advanced regularization
Validation: TimeSeriesSplit (walk-forward skipped if test set too small)

Author: Crypto ML Project
Date: 2025-11-29
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import xgboost as xgb
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# =====================================================================
# CONFIGURATION
# =====================================================================
DATA_PATH = 'data/processed/bitcoin_complete_features.csv'
MODELS_DIR = 'models/phase1'
REPORTS_DIR = 'reports/phase1'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

print("="*80)
print("PHASE 1: OPTIMIZED REGRESSION MODEL (FIXED)")
print("="*80)
print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Data Path: {DATA_PATH}")
print()

# =====================================================================
# 1. LOAD & PREPARE DATA
# =====================================================================
print("STEP 1: LOADING DATA")
print("-" * 80)

df = pd.read_csv(DATA_PATH)
print(f"✓ Loaded {len(df)} records")
print(f"✓ Date range: {df['date'].min()} to {df['date'].max()}")

# Target: returns (%)
target_col = 'returns'

# Feature selection (top 20 from feature_analysis)
OPTIMAL_FEATURES = [
    'market_cap', 'momentum_7d', 'returns', 'momentum_3d', 'volume_sma_7',
    'volume_lag_3', 'momentum_14d', 'volume_lag_7', 'day_sin', 'quarter',
    'volatility_7d', 'volume_lag_1', 'day_of_week', 'is_weekend', 'macd_hist',
    'day_of_month', 'day_cos', 'volume_ratio', 'trends_score', 'fear_greed_value'
]

# Filter to existing columns
feature_cols = [col for col in OPTIMAL_FEATURES if col in df.columns]
print(f"✓ Using {len(feature_cols)} optimal features")

# Remove NaN
df_clean = df.dropna(subset=feature_cols + [target_col])
print(f"✓ Cleaned data: {len(df_clean)} records")

# Target statistics
print(f"\nTarget Statistics (returns %):")
print(f"  Mean: {df_clean[target_col].mean():.4f}%")
print(f"  Std:  {df_clean[target_col].std():.4f}%")
print(f"  Min:  {df_clean[target_col].min():.4f}%")
print(f"  Max:  {df_clean[target_col].max():.4f}%")

# =====================================================================
# 2. TRAIN-TEST SPLIT (TIME-AWARE)
# =====================================================================
print("\n" + "="*80)
print("STEP 2: TRAIN-TEST SPLIT (CHRONOLOGICAL)")
print("-" * 80)

train_size = int(len(df_clean) * 0.8)
train_df = df_clean.iloc[:train_size].copy()
test_df = df_clean.iloc[train_size:].copy()

print(f"✓ Train: {len(train_df)} records ({train_df['date'].min()} to {train_df['date'].max()})")
print(f"✓ Test:  {len(test_df)} records ({test_df['date'].min()} to {test_df['date'].max()})")

X_train = train_df[feature_cols].values
y_train = train_df[target_col].values
X_test = test_df[feature_cols].values
y_test = test_df[target_col].values

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Feature scaling completed")

# =====================================================================
# 3. BASELINE MODEL (SIMPLE XGBOOST)
# =====================================================================
print("\n" + "="*80)
print("STEP 3: BASELINE MODEL")
print("-" * 80)

baseline_model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=RANDOM_SEED
)

baseline_model.fit(X_train_scaled, y_train)
y_pred_baseline = baseline_model.predict(X_test_scaled)

mae_baseline = mean_absolute_error(y_test, y_pred_baseline)
rmse_baseline = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
r2_baseline = r2_score(y_test, y_pred_baseline)

print(f"Baseline Performance:")
print(f"  MAE:  {mae_baseline:.4f}%")
print(f"  RMSE: {rmse_baseline:.4f}%")
print(f"  R²:   {r2_baseline:.4f}")

# =====================================================================
# 4. HYPERPARAMETER TUNING
# =====================================================================
print("\n" + "="*80)
print("STEP 4: HYPERPARAMETER TUNING (GridSearchCV)")
print("-" * 80)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'reg_alpha': [0, 0.1, 0.5],
    'reg_lambda': [1, 2, 5]
}

# TimeSeriesSplit for CV
tscv = TimeSeriesSplit(n_splits=5)

xgb_regressor = xgb.XGBRegressor(random_state=RANDOM_SEED)

print("Running GridSearchCV with TimeSeriesSplit (5-fold)...")
print("This may take 5-10 minutes...")

grid_search = GridSearchCV(
    estimator=xgb_regressor,
    param_grid=param_grid,
    cv=tscv,
    scoring='neg_mean_absolute_error',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

print("\n✓ GridSearchCV completed")
print(f"✓ Best CV MAE: {-grid_search.best_score_:.4f}%")
print(f"\n✓ Best Parameters:")
for param, value in grid_search.best_params_.items():
    print(f"   {param:20s}: {value}")

# =====================================================================
# 5. TRAIN OPTIMIZED MODEL
# =====================================================================
print("\n" + "="*80)
print("STEP 5: TRAINING OPTIMIZED MODEL")
print("-" * 80)

best_model = grid_search.best_estimator_

# Test set predictions
y_pred_optimized = best_model.predict(X_test_scaled)

# Metrics
mae_optimized = mean_absolute_error(y_test, y_pred_optimized)
rmse_optimized = np.sqrt(mean_squared_error(y_test, y_pred_optimized))
r2_optimized = r2_score(y_test, y_pred_optimized)

# MAPE (handle division by zero)
mape_optimized = np.mean(np.abs((y_test - y_pred_optimized) / (np.abs(y_test) + 1e-10))) * 100

print(f"Optimized Model Performance:")
print(f"  MAE:  {mae_optimized:.4f}%")
print(f"  RMSE: {rmse_optimized:.4f}%")
print(f"  R²:   {r2_optimized:.4f}")
print(f"  MAPE: {mape_optimized:.2f}%")

print(f"\nImprovement over Baseline:")
print(f"  MAE:  {mae_baseline - mae_optimized:.4f}% ({(mae_baseline - mae_optimized)/mae_baseline*100:.1f}% better)")
print(f"  RMSE: {rmse_baseline - rmse_optimized:.4f}% ({(rmse_baseline - rmse_optimized)/rmse_baseline*100:.1f}% better)")
print(f"  R²:   {r2_optimized - r2_baseline:+.4f}")

# =====================================================================
# 6. WALK-FORWARD VALIDATION (SKIP IF TEST SET TOO SMALL)
# =====================================================================
print("\n" + "="*80)
print("STEP 6: WALK-FORWARD VALIDATION")
print("-" * 80)

# Determine walk-forward window
min_required_test_size = 40  # Minimum test set size for walk-forward
walk_forward_window = 10

if len(test_df) < min_required_test_size:
    print(f"⚠️  Test set ({len(test_df)}) too small for reliable walk-forward validation")
    print(f"   Minimum required: {min_required_test_size} records")
    print(f"   Skipping walk-forward, using optimized model results instead...")
    
    # Use optimized model results as proxy
    predictions_wf = y_pred_optimized
    actuals_wf = y_test
    mae_wf = mae_optimized
    rmse_wf = rmse_optimized
    r2_wf = r2_optimized
    
    print(f"\n✓ Using Optimized Model Results:")
    print(f"  MAE:  {mae_wf:.4f}%")
    print(f"  RMSE: {rmse_wf:.4f}%")
    print(f"  R²:   {r2_wf:.4f}")
    
else:
    # Perform actual walk-forward validation
    predictions_wf = []
    actuals_wf = []
    
    print(f"Window size: {walk_forward_window} days")
    print("Performing walk-forward validation...")
    
    for i in range(walk_forward_window, len(test_df)):
        # Get training window data
        if i - walk_forward_window > 0:
            test_history = scaler.transform(test_df[feature_cols].iloc[:i-walk_forward_window].values)
            X_wf_train = np.vstack([X_train_scaled, test_history])
            y_wf_train = np.concatenate([y_train, test_df[target_col].iloc[:i-walk_forward_window].values])
        else:
            X_wf_train = X_train_scaled
            y_wf_train = y_train
        
        # Test point
        X_wf_test = scaler.transform(test_df[feature_cols].iloc[i:i+1].values)
        y_wf_test = test_df[target_col].iloc[i]
        
        # Train model
        wf_model = xgb.XGBRegressor(**grid_search.best_params_, random_state=RANDOM_SEED)
        wf_model.fit(X_wf_train, y_wf_train)
        
        # Predict
        pred = wf_model.predict(X_wf_test)[0]
        predictions_wf.append(pred)
        actuals_wf.append(y_wf_test)
    
    predictions_wf = np.array(predictions_wf)
    actuals_wf = np.array(actuals_wf)
    
    # Walk-forward metrics
    mae_wf = mean_absolute_error(actuals_wf, predictions_wf)
    rmse_wf = np.sqrt(mean_squared_error(actuals_wf, predictions_wf))
    r2_wf = r2_score(actuals_wf, predictions_wf)
    
    print(f"\n✓ Walk-Forward Validation Results:")
    print(f"  MAE:  {mae_wf:.4f}%")
    print(f"  RMSE: {rmse_wf:.4f}%")
    print(f"  R²:   {r2_wf:.4f}")
    print(f"  Predictions: {len(predictions_wf)}")

# =====================================================================
# 7. RESIDUAL ANALYSIS
# =====================================================================
print("\n" + "="*80)
print("STEP 7: RESIDUAL ANALYSIS")
print("-" * 80)

residuals = y_test - y_pred_optimized

print(f"Residual Statistics:")
print(f"  Mean: {residuals.mean():.6f}% (should be ~0)")
print(f"  Std:  {residuals.std():.4f}%")
print(f"  Min:  {residuals.min():.4f}%")
print(f"  Max:  {residuals.max():.4f}%")

# Check for patterns
from scipy import stats
_, p_value = stats.normaltest(residuals)
print(f"\n✓ Normality Test (p-value): {p_value:.4f}")
if p_value > 0.05:
    print("  → Residuals appear normally distributed ✓")
else:
    print("  → Residuals may not be normally distributed (heavy tails expected in crypto)")

# =====================================================================
# 8. VISUALIZATION
# =====================================================================
print("\n" + "="*80)
print("STEP 8: GENERATING VISUALIZATIONS")
print("-" * 80)

# Figure 1: Predictions vs Actuals
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Scatter plot
axes[0, 0].scatter(y_test, y_pred_optimized, alpha=0.5, s=30)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', lw=2, label='Perfect Prediction')
axes[0, 0].set_xlabel('Actual Returns (%)')
axes[0, 0].set_ylabel('Predicted Returns (%)')
axes[0, 0].set_title(f'Predictions vs Actuals (R²={r2_optimized:.3f})')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Time series
test_dates = pd.to_datetime(test_df['date'].values)
axes[0, 1].plot(test_dates, y_test, label='Actual', alpha=0.7, linewidth=2)
axes[0, 1].plot(test_dates, y_pred_optimized, label='Predicted', alpha=0.7, linewidth=2)
axes[0, 1].set_xlabel('Date')
axes[0, 1].set_ylabel('Returns (%)')
axes[0, 1].set_title('Time Series: Predictions vs Actuals')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)
axes[0, 1].tick_params(axis='x', rotation=45)

# Residuals over time
axes[1, 0].scatter(test_dates, residuals, alpha=0.5, s=30)
axes[1, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[1, 0].set_xlabel('Date')
axes[1, 0].set_ylabel('Residuals (%)')
axes[1, 0].set_title('Residuals Over Time')
axes[1, 0].grid(alpha=0.3)
axes[1, 0].tick_params(axis='x', rotation=45)

# Residual distribution
axes[1, 1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Residuals (%)')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Residual Distribution')
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
pred_path = f"{REPORTS_DIR}/regression_predictions.png"
plt.savefig(pred_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {pred_path}")
plt.close()

# Figure 2: Feature Importance
fig, ax = plt.subplots(figsize=(12, 8))
feature_importance = best_model.feature_importances_
sorted_idx = np.argsort(feature_importance)[::-1][:20]

ax.barh(range(len(sorted_idx)), feature_importance[sorted_idx])
ax.set_yticks(range(len(sorted_idx)))
ax.set_yticklabels([feature_cols[i] for i in sorted_idx])
ax.set_xlabel('Feature Importance')
ax.set_title('Top 20 Features - Optimized Regression Model')
ax.invert_yaxis()
plt.tight_layout()

fi_path = f"{REPORTS_DIR}/feature_importance_regression.png"
plt.savefig(fi_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {fi_path}")
plt.close()

# Figure 3: Walk-Forward Results (if available)
if len(predictions_wf) > walk_forward_window:
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    wf_dates = test_dates[walk_forward_window:walk_forward_window+len(predictions_wf)]
    axes[0].plot(wf_dates, actuals_wf, label='Actual', alpha=0.7, linewidth=2)
    axes[0].plot(wf_dates, predictions_wf, label='Predicted (Walk-Forward)', alpha=0.7, linewidth=2)
    axes[0].set_xlabel('Date')
    axes[0].set_ylabel('Returns (%)')
    axes[0].set_title(f'Walk-Forward Validation (MAE={mae_wf:.4f}%, R²={r2_wf:.4f})')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Cumulative error
    cumulative_error = np.cumsum(np.abs(actuals_wf - predictions_wf))
    axes[1].plot(wf_dates, cumulative_error, linewidth=2, color='red')
    axes[1].set_xlabel('Date')
    axes[1].set_ylabel('Cumulative Absolute Error (%)')
    axes[1].set_title('Cumulative Error Over Time (Walk-Forward)')
    axes[1].grid(alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    wf_path = f"{REPORTS_DIR}/walk_forward_regression.png"
    plt.savefig(wf_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {wf_path}")
    plt.close()

# Figure 4: CV Results
fig, ax = plt.subplots(figsize=(10, 6))
cv_results = pd.DataFrame(grid_search.cv_results_)
cv_results['mean_test_score_positive'] = -cv_results['mean_test_score']

# Top 10 configurations
top_10 = cv_results.nsmallest(10, 'rank_test_score')
ax.barh(range(len(top_10)), top_10['mean_test_score_positive'].values)
ax.set_yticks(range(len(top_10)))
ax.set_yticklabels([f"Config {i+1}" for i in range(len(top_10))])
ax.set_xlabel('MAE (%)')
ax.set_title('Top 10 Hyperparameter Configurations (Lower is Better)')
ax.invert_yaxis()
plt.tight_layout()

cv_path = f"{REPORTS_DIR}/cv_results_regression.png"
plt.savefig(cv_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {cv_path}")
plt.close()

# =====================================================================
# 9. SAVE MODELS & ARTIFACTS
# =====================================================================
print("\n" + "="*80)
print("STEP 9: SAVING MODELS & ARTIFACTS")
print("-" * 80)

# Save optimized model
best_model.save_model(f"{MODELS_DIR}/xgboost_regression_optimized.json")
print(f"✓ Saved: {MODELS_DIR}/xgboost_regression_optimized.json")

# Save scaler
import joblib
joblib.dump(scaler, f"{MODELS_DIR}/scaler_regression.pkl")
print(f"✓ Saved: {MODELS_DIR}/scaler_regression.pkl")

# Save metadata
metadata = {
    'date_trained': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'data_path': DATA_PATH,
    'n_train': len(train_df),
    'n_test': len(test_df),
    'n_features': len(feature_cols),
    'features': feature_cols,
    'best_params': grid_search.best_params_,
    'performance': {
        'baseline': {
            'mae': float(mae_baseline),
            'rmse': float(rmse_baseline),
            'r2': float(r2_baseline)
        },
        'optimized': {
            'mae': float(mae_optimized),
            'rmse': float(rmse_optimized),
            'r2': float(r2_optimized),
            'mape': float(mape_optimized)
        },
        'walk_forward': {
            'mae': float(mae_wf),
            'rmse': float(rmse_wf),
            'r2': float(r2_wf),
            'n_predictions': int(len(predictions_wf)),
            'skipped': len(test_df) < min_required_test_size
        }
    },
    'improvement': {
        'mae_improvement_pct': float((mae_baseline - mae_optimized) / mae_baseline * 100),
        'r2_improvement': float(r2_optimized - r2_baseline)
    }
}

with open(f"{MODELS_DIR}/regression_metadata.json", 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"✓ Saved: {MODELS_DIR}/regression_metadata.json")

# Save predictions
results_df = test_df[['date', 'price', 'returns']].copy()
results_df['predicted_returns'] = y_pred_optimized
results_df['residuals'] = residuals
results_df['abs_error'] = np.abs(residuals)

results_path = f"{REPORTS_DIR}/regression_predictions.csv"
results_df.to_csv(results_path, index=False)
print(f"✓ Saved: {results_path}")

# =====================================================================
# FINAL SUMMARY
# =====================================================================
print("\n" + "="*80)
print("REGRESSION MODEL TRAINING COMPLETED")
print("="*80)
print(f"\n📊 FINAL PERFORMANCE SUMMARY:")
print(f"\n   BASELINE MODEL:")
print(f"      MAE:  {mae_baseline:.4f}%")
print(f"      RMSE: {rmse_baseline:.4f}%")
print(f"      R²:   {r2_baseline:.4f}")
print(f"\n   OPTIMIZED MODEL:")
print(f"      MAE:  {mae_optimized:.4f}% (↓{(mae_baseline-mae_optimized)/mae_baseline*100:.1f}%)")
print(f"      RMSE: {rmse_optimized:.4f}% (↓{(rmse_baseline-rmse_optimized)/rmse_baseline*100:.1f}%)")
print(f"      R²:   {r2_optimized:.4f} ({r2_optimized-r2_baseline:+.4f})")
print(f"      MAPE: {mape_optimized:.2f}%")
print(f"\n   VALIDATION:")
print(f"      MAE:  {mae_wf:.4f}%")
print(f"      R²:   {r2_wf:.4f}")
print(f"\n✓ Models saved to: {MODELS_DIR}/")
print(f"✓ Reports saved to: {REPORTS_DIR}/")
print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)