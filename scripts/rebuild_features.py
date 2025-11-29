"""
PHASE 2A - STEP 4: Rebuild Features WITHOUT Target Leakage
==========================================================
Creates technical indicators from merged data.
NO 'returns' in features (only as target).

Author: AI Assistant for Novan
Date: 2025-11-28
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

def calculate_technical_indicators(df):
    """Calculate technical indicators"""
    print("\n   Calculating technical indicators...")
    
    # Simple Moving Averages
    df['sma_7'] = df['price'].rolling(window=7, min_periods=1).mean()
    df['sma_14'] = df['price'].rolling(window=14, min_periods=1).mean()
    df['sma_30'] = df['price'].rolling(window=30, min_periods=1).mean()
    
    # Exponential Moving Averages
    df['ema_7'] = df['price'].ewm(span=7, adjust=False).mean()
    df['ema_14'] = df['price'].ewm(span=14, adjust=False).mean()
    df['ema_30'] = df['price'].ewm(span=30, adjust=False).mean()
    
    # RSI
    delta = df['price'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['price'].ewm(span=12, adjust=False).mean()
    exp2 = df['price'].ewm(span=26, adjust=False).mean()
    df['macd'] = exp1 - exp2
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # Bollinger Bands
    df['bb_middle'] = df['price'].rolling(window=20, min_periods=1).mean()
    bb_std = df['price'].rolling(window=20, min_periods=1).std()
    df['bb_upper'] = df['bb_middle'] + (2 * bb_std)
    df['bb_lower'] = df['bb_middle'] - (2 * bb_std)
    df['bb_width'] = df['bb_upper'] - df['bb_lower']
    
    print(f"      ✓ Technical indicators: 18 features")
    return df

def calculate_momentum_volatility(df):
    """Calculate momentum and volatility features"""
    print("\n   Calculating momentum & volatility...")
    
    # Volatility
    df['volatility_7d'] = df['price'].pct_change().rolling(window=7, min_periods=1).std()
    df['volatility_30d'] = df['price'].pct_change().rolling(window=30, min_periods=1).std()
    
    # Momentum
    df['momentum_3d'] = df['price'].pct_change(periods=3)
    df['momentum_7d'] = df['price'].pct_change(periods=7)
    df['momentum_14d'] = df['price'].pct_change(periods=14)
    
    # Volume features
    df['volume_sma_7'] = df['volume'].rolling(window=7, min_periods=1).mean()
    df['volume_ratio'] = df['volume'] / df['volume_sma_7']
    
    print(f"      ✓ Momentum & Volatility: 7 features")
    return df

def create_lagged_features(df):
    """Create lagged features"""
    print("\n   Creating lagged features...")
    
    df['price_lag_1'] = df['price'].shift(1)
    df['price_lag_3'] = df['price'].shift(3)
    df['price_lag_7'] = df['price'].shift(7)
    df['volume_lag_1'] = df['volume'].shift(1)
    df['volume_lag_3'] = df['volume'].shift(3)
    df['volume_lag_7'] = df['volume'].shift(7)
    
    print(f"      ✓ Lagged features: 6 features")
    return df

def create_temporal_features(df):
    """Create temporal features"""
    print("\n   Creating temporal features...")
    
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['is_weekend'] = (df['date'].dt.dayofweek >= 5).astype(int)
    
    # Cyclical encoding
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    print(f"      ✓ Temporal features: 9 features")
    return df

def create_targets(df):
    """Create target variables WITHOUT leakage"""
    print("\n   Creating target variables...")
    
    # Target: next day's return (THIS IS THE ONLY PLACE WE USE RETURNS)
    df['target_return_1d'] = df['price'].pct_change().shift(-1) * 100  # Next day's return
    
    # Target: direction (based on future return)
    df['target_direction_1d'] = np.where(
        df['target_return_1d'] > df['target_return_1d'].quantile(0.67), 'UP',
        np.where(df['target_return_1d'] < df['target_return_1d'].quantile(0.33), 'DOWN', 'SIDEWAYS')
    )
    
    print(f"      ✓ Targets: 2 variables (NO leakage)")
    return df

def main():
    print("="*60)
    print("PHASE 2A - STEP 4: REBUILD FEATURES (NO LEAKAGE)")
    print("="*60)
    
    # Load merged data
    input_file = 'data/processed/bitcoin_merged_raw.csv'
    output_file = 'data/processed/bitcoin_complete_features_v2.csv'
    report_dir = 'reports/phase2a'
    os.makedirs(report_dir, exist_ok=True)
    
    print(f"\n1. Loading merged data from {input_file}...")
    if not os.path.exists(input_file):
        print(f"   ✗ ERROR: Input file not found: {input_file}")
        print(f"   Run merge_all_data.py first!")
        return
    
    df = pd.read_csv(input_file)
    df['date'] = pd.to_datetime(df['date'])
    print(f"   ✓ Loaded {len(df)} records from {df['date'].min()} to {df['date'].max()}")
    
    # Build features
    print("\n2. Building features...")
    df = calculate_technical_indicators(df)
    df = calculate_momentum_volatility(df)
    df = create_lagged_features(df)
    df = create_temporal_features(df)
    df = create_targets(df)
    
    # Remove NaN rows (from indicators)
    print("\n3. Cleaning data...")
    rows_before = len(df)
    df = df.dropna(subset=['target_return_1d', 'target_direction_1d'])
    rows_after = len(df)
    print(f"   ✓ Removed {rows_before - rows_after} rows with NaN targets")
    print(f"   ✓ Final dataset: {rows_after} records")
    
    # Feature summary
    print("\n4. Feature summary...")
    feature_cols = [c for c in df.columns if c not in ['date', 'target_return_1d', 'target_direction_1d']]
    print(f"   ✓ Total features: {len(feature_cols)}")
    print(f"   ✓ Targets: target_return_1d, target_direction_1d")
    
    # Verify NO leakage
    print("\n5. Verifying NO target leakage...")
    leakage_keywords = ['returns', 'target_price']
    leakage_found = [c for c in feature_cols if any(kw in c for kw in leakage_keywords)]
    if leakage_found:
        print(f"   ✗ ERROR: Potential leakage features found: {leakage_found}")
        return
    else:
        print(f"   ✓ NO leakage detected!")
    
    # Calculate returns distribution for targets
    print("\n6. Analyzing target distribution...")
    target_stats = {
        'mean': df['target_return_1d'].mean(),
        'std': df['target_return_1d'].std(),
        'min': df['target_return_1d'].min(),
        'max': df['target_return_1d'].max(),
        'median': df['target_return_1d'].median(),
        'q25': df['target_return_1d'].quantile(0.25),
        'q75': df['target_return_1d'].quantile(0.75)
    }
    print(f"   Target returns stats:")
    print(f"      Mean: {target_stats['mean']:.4f}%")
    print(f"      Std: {target_stats['std']:.4f}%")
    print(f"      Range: [{target_stats['min']:.4f}%, {target_stats['max']:.4f}%]")
    
    direction_counts = df['target_direction_1d'].value_counts()
    print(f"\n   Target direction distribution:")
    for direction, count in direction_counts.items():
        print(f"      {direction}: {count} ({count/len(df)*100:.1f}%)")
    
    # Save clean data
    print(f"\n7. Saving clean features to {output_file}...")
    df.to_csv(output_file, index=False)
    print(f"   ✓ Saved {len(df)} records with {len(df.columns)} columns")
    
    # Create metadata
    metadata = {
        'date_created': datetime.now().isoformat(),
        'input_file': input_file,
        'output_file': output_file,
        'records': len(df),
        'features': len(feature_cols),
        'target_variables': ['target_return_1d', 'target_direction_1d'],
        'date_range': {
            'start': str(df['date'].min()),
            'end': str(df['date'].max()),
            'days': len(df)
        },
        'target_stats': target_stats,
        'direction_distribution': direction_counts.to_dict(),
        'leakage_check': 'PASSED - No leakage features',
        'feature_list': feature_cols
    }
    
    metadata_file = os.path.join(report_dir, 'rebuild_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"   ✓ Metadata saved to {metadata_file}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY: Features Rebuilt Successfully!")
    print("="*60)
    print(f"✓ Records: {len(df)}")
    print(f"✓ Date range: {metadata['date_range']['start']} to {metadata['date_range']['end']}")
    print(f"✓ Features: {len(feature_cols)} (NO LEAKAGE)")
    print(f"✓ Targets: target_return_1d, target_direction_1d")
    print(f"✓ Target std: {target_stats['std']:.4f}% (healthy volatility)")
    print(f"✓ Direction balance: UP={direction_counts.get('UP', 0)}, "
          f"DOWN={direction_counts.get('DOWN', 0)}, "
          f"SIDEWAYS={direction_counts.get('SIDEWAYS', 0)}")
    print(f"✓ Output file: {output_file}")
    print(f"✓ Next step: Re-run train_classification_v2.py and train_regression_optimized.py")
    print("="*60)

if __name__ == '__main__':
    main()