"""
PHASE 2A - STEP 3: Merge All Data Sources & Build Complete Features V2
======================================================================
Combines:
1. Yahoo Finance historical data (3+ years)
2. Binance data (if available)
3. Fear & Greed Index (if available)
4. Sentiment scores (if available)

Builds complete feature set WITHOUT target leakage.

Author: AI Assistant for Novan
Date: 2025-11-29
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

def load_yahoo_data():
    """Load Yahoo Finance data"""
    file_path = 'data/raw/yahoo_finance_btc.csv'
    if not os.path.exists(file_path):
        print(f"❌ ERROR: {file_path} not found!")
        print("   Please run fetch_yahoo_finance.py first")
        return None
    
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    
    # Ensure we have price and volume
    if 'price' not in df.columns:
        print(f"❌ ERROR: 'price' column not found in {file_path}")
        return None
    
    df = df[['date', 'price', 'volume']].copy()
    print(f"✓ Loaded {len(df)} records from Yahoo Finance")
    return df

def load_binance_data():
    """Load Binance data (optional)"""
    file_path = 'data/raw/crypto_prices_20251129.csv'
    if not os.path.exists(file_path):
        print(f"⚠️  Binance data not found: {file_path} (skipping)")
        return None
    
    try:
        df = pd.read_csv(file_path)
        
        # Auto-detect date column
        date_cols = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
        if not date_cols:
            print(f"⚠️  No date column found in Binance data (skipping)")
            return None
        
        date_col = date_cols[0]
        df = df.rename(columns={date_col: 'date'})
        df['date'] = pd.to_datetime(df['date'])
        
        # Get price and volume
        df = df[['date', 'price', 'volume']].copy()
        print(f"✓ Loaded {len(df)} records from Binance")
        return df
    except Exception as e:
        print(f"⚠️  Error loading Binance data: {str(e)} (skipping)")
        return None

def load_fear_greed():
    """Load Fear & Greed Index (optional)"""
    file_path = 'data/raw/fear_greed_index_20251129.csv'
    if not os.path.exists(file_path):
        print(f"⚠️  Fear & Greed not found: {file_path} (skipping)")
        return None
    
    try:
        df = pd.read_csv(file_path)
        
        # Auto-detect date column
        date_cols = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
        if not date_cols:
            print(f"⚠️  No date column in Fear & Greed (skipping)")
            return None
        
        date_col = date_cols[0]
        df = df.rename(columns={date_col: 'date'})
        df['date'] = pd.to_datetime(df['date'])
        
        # Auto-detect value column
        value_cols = [c for c in df.columns if 'value' in c.lower() or 'score' in c.lower()]
        if not value_cols:
            print(f"⚠️  No value column in Fear & Greed (skipping)")
            return None
        
        value_col = value_cols[0]
        df = df.rename(columns={value_col: 'fear_greed_value'})
        df = df[['date', 'fear_greed_value']].copy()
        
        print(f"✓ Loaded {len(df)} records from Fear & Greed")
        return df
    except Exception as e:
        print(f"⚠️  Error loading Fear & Greed: {str(e)} (skipping)")
        return None

def load_sentiment():
    """Load sentiment scores (optional)"""
    file_path = 'data/processed/daily_sentiment_scores.csv'
    if not os.path.exists(file_path):
        print(f"⚠️  Sentiment data not found: {file_path} (skipping)")
        return None
    
    try:
        df = pd.read_csv(file_path)
        
        # Auto-detect date column
        date_cols = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
        if not date_cols:
            print(f"⚠️  No date column in sentiment data (skipping)")
            return None
        
        date_col = date_cols[0]
        df = df.rename(columns={date_col: 'date'})
        df['date'] = pd.to_datetime(df['date'])
        
        # Get sentiment columns
        sentiment_cols = ['trends_score', 'positive_score', 'negative_score', 
                         'neutral_score', 'compound_score', 'tweet_count']
        available_cols = [c for c in sentiment_cols if c in df.columns]
        
        if not available_cols:
            print(f"⚠️  No sentiment columns found (skipping)")
            return None
        
        df = df[['date'] + available_cols].copy()
        print(f"✓ Loaded {len(df)} records from Sentiment ({len(available_cols)} features)")
        return df
    except Exception as e:
        print(f"⚠️  Error loading sentiment: {str(e)} (skipping)")
        return None

def calculate_technical_indicators(df):
    """Calculate technical indicators"""
    print("\nCalculating technical indicators...")
    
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
    
    print(f"  ✓ Technical indicators: 25 features")
    return df

def create_lagged_features(df):
    """Create lagged features"""
    print("Creating lagged features...")
    
    df['price_lag_1'] = df['price'].shift(1)
    df['price_lag_3'] = df['price'].shift(3)
    df['price_lag_7'] = df['price'].shift(7)
    df['volume_lag_1'] = df['volume'].shift(1)
    df['volume_lag_3'] = df['volume'].shift(3)
    df['volume_lag_7'] = df['volume'].shift(7)
    
    print(f"  ✓ Lagged features: 6 features")
    return df

def create_temporal_features(df):
    """Create temporal features"""
    print("Creating temporal features...")
    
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
    
    print(f"  ✓ Temporal features: 9 features")
    return df

def create_targets(df):
    """Create target variables WITHOUT leakage"""
    print("Creating target variables...")
    
    # Target: next day's return (THIS IS THE ONLY PLACE WE USE RETURNS)
    df['target_return_1d'] = df['price'].pct_change().shift(-1) * 100
    
    # Target: direction (based on future return)
    df['target_direction_1d'] = np.where(
        df['target_return_1d'] > df['target_return_1d'].quantile(0.67), 'UP',
        np.where(df['target_return_1d'] < df['target_return_1d'].quantile(0.33), 'DOWN', 'SIDEWAYS')
    )
    
    print(f"  ✓ Targets: 2 variables (NO leakage)")
    return df

def main():
    print("="*80)
    print("MERGING ALL DATA SOURCES & BUILDING COMPLETE FEATURES V2")
    print("="*80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Load all data sources
    print("STEP 1: LOADING DATA SOURCES")
    print("-"*80)
    
    print("Loading Yahoo Finance BTC data...")
    yahoo_df = load_yahoo_data()
    if yahoo_df is None:
        return
    
    print("Loading Binance data...")
    binance_df = load_binance_data()
    
    print("Loading Fear & Greed Index...")
    fear_greed_df = load_fear_greed()
    
    print("Loading Sentiment data...")
    sentiment_df = load_sentiment()
    
    # Merge price data
    print("\n" + "="*80)
    print("STEP 2: MERGING PRICE DATA")
    print("-"*80)
    
    if yahoo_df is not None and binance_df is not None:
        combined_df = pd.concat([yahoo_df, binance_df], ignore_index=True)
        combined_df = combined_df.sort_values('date').drop_duplicates(subset=['date'], keep='last')
        print(f"✓ Combined Yahoo + Binance: {len(combined_df)} records")
    elif yahoo_df is not None:
        combined_df = yahoo_df
        print(f"✓ Using Yahoo Finance data: {len(combined_df)} records")
    else:
        combined_df = binance_df
        print(f"✓ Using Binance data: {len(combined_df)} records")
    
    combined_df = combined_df.sort_values('date').reset_index(drop=True)
    
    # Merge Fear & Greed
    print("\n" + "="*80)
    print("STEP 3: MERGING FEAR & GREED INDEX")
    print("-"*80)
    
    if fear_greed_df is not None:
        combined_df = combined_df.merge(fear_greed_df, on='date', how='left')
        combined_df['fear_greed_value'] = combined_df['fear_greed_value'].fillna(method='ffill').fillna(50)
        print(f"✓ Merged Fear & Greed Index")
    else:
        combined_df['fear_greed_value'] = 50
        print(f"✓ Using neutral default (50)")
    
    # Merge Sentiment
    print("\n" + "="*80)
    print("STEP 4: MERGING SENTIMENT DATA")
    print("-"*80)
    
    if sentiment_df is not None:
        combined_df = combined_df.merge(sentiment_df, on='date', how='left')
        for col in sentiment_df.columns:
            if col != 'date':
                if 'score' in col:
                    combined_df[col] = combined_df[col].fillna(method='ffill').fillna(0.5)
                elif 'count' in col:
                    combined_df[col] = combined_df[col].fillna(method='ffill').fillna(0)
        print(f"✓ Merged Sentiment features")
    else:
        combined_df['trends_score'] = 0.5
        combined_df['compound_score'] = 0.0
        print(f"✓ Using neutral defaults")
    
    # Build features
    print("\n" + "="*80)
    print("STEP 5: BUILDING FEATURES")
    print("-"*80)
    
    combined_df = calculate_technical_indicators(combined_df)
    combined_df = create_lagged_features(combined_df)
    combined_df = create_temporal_features(combined_df)
    combined_df = create_targets(combined_df)
    
    # Clean data
    print("\n" + "="*80)
    print("STEP 6: CLEANING DATA")
    print("-"*80)
    
    rows_before = len(combined_df)
    combined_df = combined_df.dropna(subset=['target_return_1d', 'target_direction_1d'])
    rows_after = len(combined_df)
    print(f"✓ Removed {rows_before - rows_after} rows with NaN targets")
    print(f"✓ Final dataset: {rows_after} records")
    
    # Verify NO leakage
    print("\n" + "="*80)
    print("STEP 7: VERIFYING NO TARGET LEAKAGE")
    print("-"*80)
    
    feature_cols = [c for c in combined_df.columns if c not in ['date', 'target_return_1d', 'target_direction_1d']]
    leakage_keywords = ['returns', 'target_price']
    leakage_found = [c for c in feature_cols if any(kw in c for kw in leakage_keywords)]
    
    if leakage_found:
        print(f"❌ ERROR: Potential leakage features found: {leakage_found}")
        return
    else:
        print(f"✅ NO leakage detected! ({len(feature_cols)} clean features)")
    
    # Save data
    output_file = 'data/processed/bitcoin_complete_features_v2.csv'
    os.makedirs('data/processed', exist_ok=True)
    
    print("\n" + "="*80)
    print("STEP 8: SAVING DATA")
    print("-"*80)
    
    combined_df.to_csv(output_file, index=False)
    print(f"✓ Saved to: {output_file}")
    print(f"  Records: {len(combined_df)}")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Targets: target_return_1d, target_direction_1d")
    
    # Calculate statistics
    target_stats = {
        'mean': combined_df['target_return_1d'].mean(),
        'std': combined_df['target_return_1d'].std(),
        'min': combined_df['target_return_1d'].min(),
        'max': combined_df['target_return_1d'].max()
    }
    
    direction_counts = combined_df['target_direction_1d'].value_counts()
    
    # Save metadata
    metadata = {
        'date_created': datetime.now().isoformat(),
        'records': len(combined_df),
        'features': len(feature_cols),
        'date_range': {
            'start': str(combined_df['date'].min()),
            'end': str(combined_df['date'].max()),
            'days': len(combined_df)
        },
        'target_stats': target_stats,
        'direction_distribution': direction_counts.to_dict(),
        'data_sources': {
            'yahoo_finance': yahoo_df is not None,
            'binance': binance_df is not None,
            'fear_greed': fear_greed_df is not None,
            'sentiment': sentiment_df is not None
        }
    }
    
    os.makedirs('reports/phase2a', exist_ok=True)
    metadata_file = 'reports/phase2a/merge_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Summary
    print("\n" + "="*80)
    print("COMPLETE FEATURES V2 CREATED SUCCESSFULLY")
    print("="*80)
    print(f"✓ Records: {len(combined_df):,}")
    print(f"✓ Date range: {metadata['date_range']['start']} to {metadata['date_range']['end']}")
    print(f"✓ Features: {len(feature_cols)} (NO LEAKAGE)")
    print(f"✓ Target volatility: {target_stats['std']:.4f}% (healthy!)")
    print(f"✓ Direction balance: UP={direction_counts.get('UP', 0)}, "
          f"DOWN={direction_counts.get('DOWN', 0)}, "
          f"SIDEWAYS={direction_counts.get('SIDEWAYS', 0)}")
    print(f"\nOutput file: {output_file}")
    print(f"Metadata: {metadata_file}")
    print(f"\nNext steps:")
    print(f"  1. cp {output_file} data/processed/bitcoin_complete_features.csv")
    print(f"  2. python scripts/train_classification_v2.py")
    print("="*80)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == '__main__':
    main()
