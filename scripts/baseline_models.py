"""
PHASE 1 - WEEK 1: BASELINE MODELS COMPARISON
=============================================
Implements traditional baseline models for comparison:
1. Naive (persistence model)
2. Moving Average (MA)
3. ARIMA/SARIMA (classical time series)
4. Simple LSTM (deep learning baseline)

Author: Crypto ML Project
Date: 2025-11-28
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

import os
import json
from datetime import datetime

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
print("PHASE 1: BASELINE MODELS COMPARISON")
print("="*80)
print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# =====================================================================
# 1. LOAD DATA
# =====================================================================
print("STEP 1: LOADING DATA")
print("-" * 80)

df = pd.read_csv(DATA_PATH)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

print(f"✓ Loaded {len(df)} records")
print(f"✓ Date range: {df['date'].min()} to {df['date'].max()}")

# Train-test split (80-20)
train_size = int(len(df) * 0.8)
train_df = df.iloc[:train_size].copy()
test_df = df.iloc[train_size:].copy()

print(f"✓ Train: {len(train_df)} records")
print(f"✓ Test:  {len(test_df)} records")

# Target variable
target = 'returns'
y_train = train_df[target].values
y_test = test_df[target].values

# =====================================================================
# 2. BASELINE 1: NAIVE (PERSISTENCE MODEL)
# =====================================================================
print("\n" + "="*80)
print("BASELINE 1: NAIVE MODEL (Predict Last Observed Value)")
print("-" * 80)

# Prediction: tomorrow's return = today's return
y_pred_naive = np.concatenate([[y_train[-1]], y_test[:-1]])

mae_naive = mean_absolute_error(y_test, y_pred_naive)
rmse_naive = np.sqrt(mean_squared_error(y_test, y_pred_naive))
r2_naive = r2_score(y_test, y_pred_naive)

print(f"Performance:")
print(f"  MAE:  {mae_naive:.4f}%")
print(f"  RMSE: {rmse_naive:.4f}%")
print(f"  R²:   {r2_naive:.4f}")

# =====================================================================
# 3. BASELINE 2: MOVING AVERAGE
# =====================================================================
print("\n" + "="*80)
print("BASELINE 2: MOVING AVERAGE (MA-7)")
print("-" * 80)

# Calculate 7-day MA
window = 7
ma_series = df[target].rolling(window=window).mean()

# Predictions for test set
y_pred_ma = ma_series.iloc[train_size:train_size + len(test_df)].values

# Handle NaN at the beginning
valid_mask = ~np.isnan(y_pred_ma)
y_test_valid = y_test[valid_mask]
y_pred_ma_valid = y_pred_ma[valid_mask]

mae_ma = mean_absolute_error(y_test_valid, y_pred_ma_valid)
rmse_ma = np.sqrt(mean_squared_error(y_test_valid, y_pred_ma_valid))
r2_ma = r2_score(y_test_valid, y_pred_ma_valid)

print(f"Performance:")
print(f"  MAE:  {mae_ma:.4f}%")
print(f"  RMSE: {rmse_ma:.4f}%")
print(f"  R²:   {r2_ma:.4f}")
print(f"  Valid predictions: {len(y_pred_ma_valid)}/{len(y_test)}")

# =====================================================================
# 4. BASELINE 3: ARIMA
# =====================================================================
print("\n" + "="*80)
print("BASELINE 3: ARIMA MODEL")
print("-" * 80)

try:
    from statsmodels.tsa.arima.model import ARIMA
    
    print("Training ARIMA(1,1,1)...")
    
    # Fit ARIMA on train data
    arima_model = ARIMA(y_train, order=(1, 1, 1))
    arima_fit = arima_model.fit()
    
    print("✓ ARIMA model fitted")
    
    # Forecast test period
    forecast = arima_fit.forecast(steps=len(y_test))
    y_pred_arima = forecast
    
    mae_arima = mean_absolute_error(y_test, y_pred_arima)
    rmse_arima = np.sqrt(mean_squared_error(y_test, y_pred_arima))
    r2_arima = r2_score(y_test, y_pred_arima)
    
    print(f"Performance:")
    print(f"  MAE:  {mae_arima:.4f}%")
    print(f"  RMSE: {rmse_arima:.4f}%")
    print(f"  R²:   {r2_arima:.4f}")
    
    arima_available = True

except ImportError:
    print("⚠️  statsmodels not available, skipping ARIMA")
    y_pred_arima = np.zeros_like(y_test)
    mae_arima = rmse_arima = r2_arima = np.nan
    arima_available = False
except Exception as e:
    print(f"⚠️  ARIMA training failed: {e}")
    y_pred_arima = np.zeros_like(y_test)
    mae_arima = rmse_arima = r2_arima = np.nan
    arima_available = False

# =====================================================================
# 5. BASELINE 4: SIMPLE LSTM
# =====================================================================
print("\n" + "="*80)
print("BASELINE 4: SIMPLE LSTM")
print("-" * 80)

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    
    # Set TensorFlow seed
    tf.random.set_seed(RANDOM_SEED)
    
    # Prepare sequences
    lookback = 10
    
    def create_sequences(data, lookback):
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i-lookback:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    # Scale data
    scaler_lstm = MinMaxScaler()
    returns_scaled = scaler_lstm.fit_transform(df[target].values.reshape(-1, 1))
    
    # Split
    train_scaled = returns_scaled[:train_size]
    test_scaled = returns_scaled[train_size:]
    
    # Create sequences
    X_train_lstm, y_train_lstm = create_sequences(train_scaled, lookback)
    X_test_lstm, y_test_lstm = create_sequences(test_scaled, lookback)
    
    # Reshape for LSTM [samples, timesteps, features]
    X_train_lstm = X_train_lstm.reshape(X_train_lstm.shape[0], X_train_lstm.shape[1], 1)
    X_test_lstm = X_test_lstm.reshape(X_test_lstm.shape[0], X_test_lstm.shape[1], 1)
    
    print(f"✓ LSTM data prepared:")
    print(f"  Train sequences: {X_train_lstm.shape}")
    print(f"  Test sequences:  {X_test_lstm.shape}")
    
    # Build model
    lstm_model = Sequential([
        LSTM(50, activation='relu', return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(50, activation='relu'),
        Dropout(0.2),
        Dense(1)
    ])
    
    lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    print("\nTraining LSTM (this may take 2-3 minutes)...")
    
    # Train
    history = lstm_model.fit(
        X_train_lstm, y_train_lstm,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )
    
    print("✓ LSTM training completed")
    
    # Predict
    y_pred_lstm_scaled = lstm_model.predict(X_test_lstm, verbose=0)
    y_pred_lstm = scaler_lstm.inverse_transform(y_pred_lstm_scaled).flatten()
    
    # Actual values (corresponding to test sequences)
    y_test_lstm_actual = scaler_lstm.inverse_transform(y_test_lstm).flatten()
    
    # Metrics
    mae_lstm = mean_absolute_error(y_test_lstm_actual, y_pred_lstm)
    rmse_lstm = np.sqrt(mean_squared_error(y_test_lstm_actual, y_pred_lstm))
    r2_lstm = r2_score(y_test_lstm_actual, y_pred_lstm)
    
    print(f"\nPerformance:")
    print(f"  MAE:  {mae_lstm:.4f}%")
    print(f"  RMSE: {rmse_lstm:.4f}%")
    print(f"  R²:   {r2_lstm:.4f}")
    
    lstm_available = True
    
    # Save LSTM model
    lstm_model.save(f"{MODELS_DIR}/lstm_baseline.h5")
    print(f"✓ Saved: {MODELS_DIR}/lstm_baseline.h5")

except ImportError:
    print("⚠️  TensorFlow not available, skipping LSTM")
    y_pred_lstm = np.zeros_like(y_test)
    y_test_lstm_actual = y_test
    mae_lstm = rmse_lstm = r2_lstm = np.nan
    lstm_available = False
except Exception as e:
    print(f"⚠️  LSTM training failed: {e}")
    y_pred_lstm = np.zeros_like(y_test)
    y_test_lstm_actual = y_test
    mae_lstm = rmse_lstm = r2_lstm = np.nan
    lstm_available = False

# =====================================================================
# 6. COMPARISON SUMMARY
# =====================================================================
print("\n" + "="*80)
print("BASELINE MODELS COMPARISON")
print("="*80)

results = {
    'Model': ['Naive', 'Moving Average', 'ARIMA', 'LSTM'],
    'MAE (%)': [mae_naive, mae_ma, mae_arima, mae_lstm],
    'RMSE (%)': [rmse_naive, rmse_ma, rmse_arima, rmse_lstm],
    'R²': [r2_naive, r2_ma, r2_arima, r2_lstm],
    'Available': [True, True, arima_available, lstm_available]
}

results_df = pd.DataFrame(results)
print("\n" + results_df.to_string(index=False))

# Best model
valid_results = results_df[results_df['Available']]
best_idx = valid_results['MAE (%)'].idxmin()
best_model = valid_results.loc[best_idx, 'Model']
best_mae = valid_results.loc[best_idx, 'MAE (%)']

print(f"\n✓ Best Baseline Model: {best_model} (MAE: {best_mae:.4f}%)")

# =====================================================================
# 7. VISUALIZATION
# =====================================================================
print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("-" * 80)

# Figure 1: Performance Comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# MAE comparison
models = results_df[results_df['Available']]['Model']
mae_values = results_df[results_df['Available']]['MAE (%)']
axes[0].bar(models, mae_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(models)])
axes[0].set_ylabel('MAE (%)')
axes[0].set_title('Mean Absolute Error Comparison')
axes[0].grid(axis='y', alpha=0.3)
axes[0].tick_params(axis='x', rotation=45)

# RMSE comparison
rmse_values = results_df[results_df['Available']]['RMSE (%)']
axes[1].bar(models, rmse_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(models)])
axes[1].set_ylabel('RMSE (%)')
axes[1].set_title('Root Mean Squared Error Comparison')
axes[1].grid(axis='y', alpha=0.3)
axes[1].tick_params(axis='x', rotation=45)

# R² comparison
r2_values = results_df[results_df['Available']]['R²']
colors = ['green' if x > 0 else 'red' for x in r2_values]
axes[2].bar(models, r2_values, color=colors, alpha=0.7)
axes[2].axhline(y=0, color='black', linestyle='--', linewidth=1)
axes[2].set_ylabel('R² Score')
axes[2].set_title('R² Score Comparison')
axes[2].grid(axis='y', alpha=0.3)
axes[2].tick_params(axis='x', rotation=45)

plt.tight_layout()
comp_path = f"{REPORTS_DIR}/baseline_comparison.png"
plt.savefig(comp_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {comp_path}")
plt.close()

# Figure 2: Predictions Time Series
fig, axes = plt.subplots(2, 2, figsize=(18, 12))

test_dates = test_df['date'].values

# Naive
axes[0, 0].plot(test_dates, y_test, label='Actual', alpha=0.7, linewidth=2)
axes[0, 0].plot(test_dates, y_pred_naive, label='Naive', alpha=0.7, linewidth=2)
axes[0, 0].set_title(f'Naive Model (MAE: {mae_naive:.4f}%)')
axes[0, 0].set_ylabel('Returns (%)')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)
axes[0, 0].tick_params(axis='x', rotation=45)

# Moving Average
axes[0, 1].plot(test_dates[valid_mask], y_test_valid, label='Actual', alpha=0.7, linewidth=2)
axes[0, 1].plot(test_dates[valid_mask], y_pred_ma_valid, label='MA-7', alpha=0.7, linewidth=2)
axes[0, 1].set_title(f'Moving Average (MAE: {mae_ma:.4f}%)')
axes[0, 1].set_ylabel('Returns (%)')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)
axes[0, 1].tick_params(axis='x', rotation=45)

# ARIMA
if arima_available:
    axes[1, 0].plot(test_dates, y_test, label='Actual', alpha=0.7, linewidth=2)
    axes[1, 0].plot(test_dates, y_pred_arima, label='ARIMA', alpha=0.7, linewidth=2)
    axes[1, 0].set_title(f'ARIMA Model (MAE: {mae_arima:.4f}%)')
else:
    axes[1, 0].text(0.5, 0.5, 'ARIMA Not Available', 
                    ha='center', va='center', transform=axes[1, 0].transAxes)
axes[1, 0].set_ylabel('Returns (%)')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)
axes[1, 0].tick_params(axis='x', rotation=45)

# LSTM
if lstm_available:
    lstm_dates = test_dates[lookback:]
    axes[1, 1].plot(lstm_dates, y_test_lstm_actual, label='Actual', alpha=0.7, linewidth=2)
    axes[1, 1].plot(lstm_dates, y_pred_lstm, label='LSTM', alpha=0.7, linewidth=2)
    axes[1, 1].set_title(f'LSTM Model (MAE: {mae_lstm:.4f}%)')
else:
    axes[1, 1].text(0.5, 0.5, 'LSTM Not Available', 
                    ha='center', va='center', transform=axes[1, 1].transAxes)
axes[1, 1].set_ylabel('Returns (%)')
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
ts_path = f"{REPORTS_DIR}/baseline_timeseries.png"
plt.savefig(ts_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {ts_path}")
plt.close()

# =====================================================================
# 8. SAVE RESULTS
# =====================================================================
print("\n" + "="*80)
print("SAVING RESULTS")
print("-" * 80)

# Save comparison table
results_path = f"{REPORTS_DIR}/baseline_results.csv"
results_df.to_csv(results_path, index=False)
print(f"✓ Saved: {results_path}")

# Save metadata
metadata = {
    'date_run': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'data_path': DATA_PATH,
    'n_train': len(train_df),
    'n_test': len(test_df),
    'models': {
        'naive': {
            'mae': float(mae_naive),
            'rmse': float(rmse_naive),
            'r2': float(r2_naive),
            'available': True
        },
        'moving_average': {
            'mae': float(mae_ma),
            'rmse': float(rmse_ma),
            'r2': float(r2_ma),
            'window': window,
            'available': True
        },
        'arima': {
            'mae': float(mae_arima) if arima_available else None,
            'rmse': float(rmse_arima) if arima_available else None,
            'r2': float(r2_arima) if arima_available else None,
            'order': '(1,1,1)',
            'available': arima_available
        },
        'lstm': {
            'mae': float(mae_lstm) if lstm_available else None,
            'rmse': float(rmse_lstm) if lstm_available else None,
            'r2': float(r2_lstm) if lstm_available else None,
            'lookback': lookback if lstm_available else None,
            'available': lstm_available
        }
    },
    'best_model': {
        'name': best_model,
        'mae': float(best_mae)
    }
}

with open(f"{MODELS_DIR}/baseline_metadata.json", 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"✓ Saved: {MODELS_DIR}/baseline_metadata.json")

# =====================================================================
# FINAL SUMMARY
# =====================================================================
print("\n" + "="*80)
print("BASELINE MODELS EVALUATION COMPLETED")
print("="*80)
print(f"\n📊 SUMMARY:")
print(f"\n   Available Models: {results_df['Available'].sum()}/4")
print(f"\n   Best Performer: {best_model}")
print(f"      MAE:  {best_mae:.4f}%")
print(f"\n   This baseline will be used for comparison with")
print(f"   advanced ML models (XGBoost, Random Forest, Ensemble)")
print(f"\n✓ Results saved to: {REPORTS_DIR}/")
print(f"✓ Models saved to: {MODELS_DIR}/")
print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)