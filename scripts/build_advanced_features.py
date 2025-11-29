"""
ADVANCED FEATURE ENGINEERING: Phase 2B
======================================
Adds 15+ advanced features to improve model performance:
1. Volatility Regime Features
2. Market Microstructure
3. Sentiment Momentum
4. Multi-Timeframe Analysis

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

def calculate_volatility_regime_features(df):
    """
    Calculate volatility regime features
    """
    print("\n1. Calculating Volatility Regime Features...")
    
    # Historical volatility (different windows)
    df['volatility_5d'] = df['price'].pct_change().rolling(window=5).std()
    df['volatility_14d'] = df['price'].pct_change().rolling(window=14).std()
    df['volatility_60d'] = df['price'].pct_change().rolling(window=60).std()
    
    # Volatility percentile rank (0-1)
    df['volatility_percentile'] = df['volatility_30d'].rolling(window=252).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 0.5
    )
    
    # Bollinger Band squeeze (narrow bands = low volatility)
    df['bb_squeeze'] = df['bb_width'] / df['bb_middle']
    df['bb_squeeze_percentile'] = df['bb_squeeze'].rolling(window=252).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 0.5
    )
    
    # Volatility regime (High/Medium/Low)
    df['volatility_regime'] = pd.cut(
        df['volatility_percentile'],
        bins=[0, 0.33, 0.67, 1.0],
        labels=[0, 1, 2]  # 0=Low, 1=Medium, 2=High
    ).astype(float)
    
    # Volatility regime change (entering/exiting high volatility)
    df['volatility_regime_change'] = df['volatility_regime'].diff()
    
    # Average True Range (ATR) - volatility measure
    high_low = df['price'] - df['price']  # Placeholder (we don't have high/low)
    df['atr_14'] = df['volatility_14d'] * df['price']  # Approximation
    df['atr_percentile'] = df['atr_14'].rolling(window=252).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 0.5
    )
    
    print(f"   ✓ Added 9 volatility regime features")
    return df

def calculate_market_microstructure_features(df):
    """
    Calculate market microstructure features
    """
    print("\n2. Calculating Market Microstructure Features...")
    
    # Price acceleration (2nd derivative)
    df['price_velocity'] = df['price'].pct_change()
    df['price_acceleration'] = df['price_velocity'].diff()
    
    # Volume momentum
    df['volume_momentum'] = df['volume'].pct_change()
    df['volume_acceleration'] = df['volume_momentum'].diff()
    
    # Price-Volume divergence
    price_direction = np.sign(df['price'].diff())
    volume_direction = np.sign(df['volume'].diff())
    df['price_volume_divergence'] = (price_direction != volume_direction).astype(int)
    
    # Volume-Price correlation (rolling 30 days)
    df['volume_price_corr_30d'] = df['price'].rolling(window=30).corr(df['volume'])
    
    # Market Efficiency Ratio (trending vs ranging)
    price_change = df['price'].diff(periods=10).abs()
    price_volatility = df['price'].diff().abs().rolling(window=10).sum()
    df['market_efficiency_ratio'] = price_change / (price_volatility + 1e-8)
    
    # Trend Strength (ADX approximation)
    df['trend_strength'] = df['market_efficiency_ratio'].rolling(window=14).mean()
    
    # Price momentum ratio (short/long)
    df['momentum_ratio_3_14'] = df['momentum_3d'] / (df['momentum_14d'] + 1e-8)
    df['momentum_ratio_7_30'] = df['momentum_7d'] / (df['price'].pct_change(periods=30) + 1e-8)
    
    print(f"   ✓ Added 10 market microstructure features")
    return df

def calculate_sentiment_momentum_features(df):
    """
    Calculate sentiment momentum features
    """
    print("\n3. Calculating Sentiment Momentum Features...")
    
    # Fear & Greed momentum
    df['fear_greed_change'] = df['fear_greed_value'].diff()
    df['fear_greed_momentum_3d'] = df['fear_greed_value'].diff(periods=3)
    df['fear_greed_momentum_7d'] = df['fear_greed_value'].diff(periods=7)
    
    # Fear & Greed acceleration
    df['fear_greed_acceleration'] = df['fear_greed_change'].diff()
    
    # Sentiment regime (Extreme Fear/Fear/Neutral/Greed/Extreme Greed)
    df['sentiment_regime'] = pd.cut(
        df['fear_greed_value'],
        bins=[0, 25, 45, 55, 75, 100],
        labels=[0, 1, 2, 3, 4]  # 0=Extreme Fear, 4=Extreme Greed
    ).astype(float)
    
    # Sentiment regime change
    df['sentiment_regime_change'] = df['sentiment_regime'].diff()
    
    # Fear & Greed vs Price divergence
    fear_greed_direction = np.sign(df['fear_greed_change'])
    price_direction = np.sign(df['price'].diff())
    df['sentiment_price_divergence'] = (fear_greed_direction != price_direction).astype(int)
    
    # Rolling correlation: Sentiment vs Price
    df['sentiment_price_corr_30d'] = df['fear_greed_value'].rolling(window=30).corr(df['price'])
    
    print(f"   ✓ Added 8 sentiment momentum features")
    return df

def calculate_multi_timeframe_features(df):
    """
    Calculate multi-timeframe features
    """
    print("\n4. Calculating Multi-Timeframe Features...")
    
    # Short-term vs Long-term SMA alignment
    df['sma_alignment_7_30'] = (df['sma_7'] > df['sma_30']).astype(int)
    df['sma_alignment_14_30'] = (df['sma_14'] > df['sma_30']).astype(int)
    
    # SMA slope (trending up/down)
    df['sma_7_slope'] = df['sma_7'].diff()
    df['sma_14_slope'] = df['sma_14'].diff()
    df['sma_30_slope'] = df['sma_30'].diff()
    
    # Multi-timeframe RSI
    # RSI divergence (price makes new high but RSI doesn't)
    df['price_rsi_divergence'] = 0  # Placeholder for now
    
    # Cross-timeframe momentum alignment
    momentum_3d_direction = np.sign(df['momentum_3d'])
    momentum_7d_direction = np.sign(df['momentum_7d'])
    momentum_14d_direction = np.sign(df['momentum_14d'])
    
    # All timeframes agree (strong signal)
    df['momentum_alignment'] = (
        (momentum_3d_direction == momentum_7d_direction) &
        (momentum_7d_direction == momentum_14d_direction)
    ).astype(int)
    
    # Momentum strength (how many timeframes agree)
    df['momentum_strength'] = (
        (momentum_3d_direction == momentum_7d_direction).astype(int) +
        (momentum_7d_direction == momentum_14d_direction).astype(int) +
        (momentum_3d_direction == momentum_14d_direction).astype(int)
    ) / 3
    
    print(f"   ✓ Added 10 multi-timeframe features")
    return df

def calculate_interaction_features(df):
    """
    Calculate interaction features (combinations)
    """
    print("\n5. Calculating Interaction Features...")
    
    # Volatility × Sentiment
    df['vol_sentiment_interaction'] = df['volatility_percentile'] * df['fear_greed_value']
    
    # Volume × Volatility
    df['volume_volatility_interaction'] = df['volume_ratio'] * df['volatility_percentile']
    
    # Trend × Sentiment
    df['trend_sentiment_interaction'] = df['market_efficiency_ratio'] * (df['fear_greed_value'] / 100)
    
    # RSI × Volatility (overbought in high volatility = strong signal)
    df['rsi_volatility_interaction'] = df['rsi'] * df['volatility_percentile']
    
    # MACD × Volume
    df['macd_volume_interaction'] = df['macd'] * df['volume_ratio']
    
    print(f"   ✓ Added 5 interaction features")
    return df

def main():
    print("="*80)
    print("ADVANCED FEATURE ENGINEERING: PHASE 2B")
    print("="*80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Load fixed data
    input_file = 'data/processed/bitcoin_complete_features_fixed.csv'
    output_file = 'data/processed/bitcoin_advanced_features.csv'
    report_dir = 'reports/phase2b'
    os.makedirs(report_dir, exist_ok=True)
    
    print("STEP 1: LOADING DATA")
    print("-"*80)
    
    if not os.path.exists(input_file):
        print(f"❌ ERROR: {input_file} not found!")
        print("   Please run fix_data_corruption.py first")
        return
    
    df = pd.read_csv(input_file)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    print(f"✓ Loaded {len(df)} records")
    print(f"✓ Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"✓ Current features: {len(df.columns)}")
    
    # Store original feature count
    original_features = len(df.columns)
    
    # Build advanced features
    print("\n" + "="*80)
    print("STEP 2: BUILDING ADVANCED FEATURES")
    print("-"*80)
    
    df = calculate_volatility_regime_features(df)
    df = calculate_market_microstructure_features(df)
    df = calculate_sentiment_momentum_features(df)
    df = calculate_multi_timeframe_features(df)
    df = calculate_interaction_features(df)
    
    # Count new features
    new_features = len(df.columns) - original_features
    
    print("\n" + "="*80)
    print("STEP 3: CLEANING DATA")
    print("-"*80)
    
    # Remove NaN from new features
    rows_before = len(df)
    
    # Get feature columns (exclude date, targets)
    exclude_cols = ['date', 'target_return_1d', 'target_direction_1d']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    # Only drop rows with NaN in critical columns (not all features)
    critical_cols = ['target_return_1d', 'target_direction_1d', 'price', 'volume']
    df = df.dropna(subset=critical_cols)
    
    # Fill NaN in other features with forward fill
    df[feature_cols] = df[feature_cols].fillna(method='ffill').fillna(method='bfill')
    
    rows_after = len(df)
    
    print(f"✓ Removed {rows_before - rows_after} rows with critical NaN")
    print(f"✓ Forward-filled remaining NaN in features")
    print(f"✓ Final records: {rows_after}")
    
    # Feature summary
    print("\n" + "="*80)
    print("STEP 4: FEATURE SUMMARY")
    print("-"*80)
    
    feature_categories = {
        'Original Features': original_features - 2,  # Exclude targets
        'Volatility Regime': 9,
        'Market Microstructure': 10,
        'Sentiment Momentum': 8,
        'Multi-Timeframe': 10,
        'Interaction': 5
    }
    
    print("Feature breakdown:")
    for category, count in feature_categories.items():
        print(f"  {category}: {count}")
    
    print(f"\n✓ Total features: {len(feature_cols)}")
    print(f"✓ New features added: {new_features}")
    
    # Verify target quality
    print("\n" + "="*80)
    print("STEP 5: VERIFYING DATA QUALITY")
    print("-"*80)
    
    target_stats = {
        'mean': df['target_return_1d'].mean(),
        'std': df['target_return_1d'].std(),
        'min': df['target_return_1d'].min(),
        'max': df['target_return_1d'].max()
    }
    
    print("Target return statistics:")
    print(f"  Mean: {target_stats['mean']:.4f}%")
    print(f"  Std:  {target_stats['std']:.4f}%")
    print(f"  Min:  {target_stats['min']:.4f}%")
    print(f"  Max:  {target_stats['max']:.4f}%")
    
    # Check class balance
    class_counts = df['target_direction_1d'].value_counts()
    print(f"\nClass distribution:")
    for cls, count in class_counts.items():
        pct = count / len(df) * 100
        print(f"  {cls}: {count} ({pct:.1f}%)")
    
    # Check for infinite values
    inf_count = np.isinf(df[feature_cols]).sum().sum()
    if inf_count > 0:
        print(f"\n⚠️  Warning: {inf_count} infinite values found, replacing with NaN...")
        df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
        df[feature_cols] = df[feature_cols].fillna(method='ffill').fillna(method='bfill')
        print(f"✓ Replaced infinite values")
    else:
        print(f"\n✓ No infinite values")
    
    # Save data
    print("\n" + "="*80)
    print("STEP 6: SAVING DATA")
    print("-"*80)
    
    df.to_csv(output_file, index=False)
    print(f"✓ Saved to: {output_file}")
    print(f"  Records: {len(df)}")
    print(f"  Features: {len(feature_cols)}")
    
    # Save metadata
    metadata = {
        'date_created': datetime.now().isoformat(),
        'input_file': input_file,
        'output_file': output_file,
        'records': len(df),
        'original_features': original_features - 2,
        'new_features': new_features,
        'total_features': len(feature_cols),
        'feature_categories': feature_categories,
        'target_stats': target_stats,
        'class_distribution': class_counts.to_dict(),
        'new_feature_list': [c for c in df.columns if c not in pd.read_csv(input_file).columns and c not in exclude_cols]
    }
    
    metadata_file = os.path.join(report_dir, 'advanced_features_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved to: {metadata_file}")
    
    # Save feature list
    feature_list_file = os.path.join(report_dir, 'advanced_feature_list.txt')
    with open(feature_list_file, 'w') as f:
        f.write("ADVANCED FEATURES LIST\n")
        f.write("="*80 + "\n\n")
        
        for category, count in feature_categories.items():
            if category == 'Original Features':
                continue
            f.write(f"{category} ({count} features):\n")
            f.write("-"*80 + "\n")
            
            category_features = []
            if category == 'Volatility Regime':
                category_features = [c for c in df.columns if 'volatility' in c or 'atr' in c or 'bb_squeeze' in c]
            elif category == 'Market Microstructure':
                category_features = [c for c in df.columns if any(x in c for x in ['acceleration', 'efficiency', 'trend_strength', 'divergence'])]
            elif category == 'Sentiment Momentum':
                category_features = [c for c in df.columns if 'fear_greed' in c or 'sentiment' in c]
            elif category == 'Multi-Timeframe':
                category_features = [c for c in df.columns if any(x in c for x in ['alignment', 'slope', 'momentum_strength'])]
            elif category == 'Interaction':
                category_features = [c for c in df.columns if 'interaction' in c]
            
            for feat in category_features:
                if feat in metadata['new_feature_list']:
                    f.write(f"  - {feat}\n")
            f.write("\n")
    
    print(f"✓ Feature list saved to: {feature_list_file}")
    
    # Summary
    print("\n" + "="*80)
    print("ADVANCED FEATURE ENGINEERING COMPLETED")
    print("="*80)
    print(f"✓ Records: {len(df)}")
    print(f"✓ Original features: {original_features - 2}")
    print(f"✓ New features: {new_features}")
    print(f"✓ Total features: {len(feature_cols)}")
    print(f"\nFeature categories added:")
    print(f"  • Volatility Regime: 9 features")
    print(f"  • Market Microstructure: 10 features")
    print(f"  • Sentiment Momentum: 8 features")
    print(f"  • Multi-Timeframe: 10 features")
    print(f"  • Interaction: 5 features")
    print(f"\nOutput file: {output_file}")
    print(f"Metadata: {metadata_file}")
    print(f"Feature list: {feature_list_file}")
    print(f"\nNext steps:")
    print(f"  1. cp {output_file} data/processed/bitcoin_complete_features.csv")
    print(f"  2. python scripts/train_all_phase1_v2.py")
    print(f"  3. python scripts/train_regression_v2.py")
    print("="*80)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == '__main__':
    main()