"""
PHASE 2C: MERGE REAL SENTIMENT DATA TO FEATURES
=================================================
Gabungkan sentiment data yang baru dikumpulkan ke dalam feature dataset

Author: AI Assistant
Date: 2024-11-29
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime

def load_existing_features():
    """Load existing feature dataset"""
    print("="*60)
    print("📂 LOADING EXISTING FEATURES")
    print("="*60)
    
    feature_files = [
        'data/processed/bitcoin_complete_features_fixed.csv',
        'data/processed/bitcoin_complete_features_v2.csv',
        'data/processed/bitcoin_complete_features.csv'
    ]
    
    for file_path in feature_files:
        if Path(file_path).exists():
            df = pd.read_csv(file_path)
            df['date'] = pd.to_datetime(df['date'])
            print(f"✅ Loaded: {file_path}")
            print(f"   Records: {len(df)}")
            print(f"   Features: {len(df.columns)}")
            print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
            return df, file_path
    
    print("❌ No existing feature file found!")
    return None, None

def load_sentiment_data():
    """Load collected sentiment data"""
    print("\n" + "="*60)
    print("📊 LOADING SENTIMENT DATA")
    print("="*60)
    
    sentiment_file = 'data/raw/sentiment_complete.csv'
    
    if not Path(sentiment_file).exists():
        print(f"❌ Sentiment file not found: {sentiment_file}")
        print("⚠️ Please run: python scripts/collect_sentiment_data.py first")
        return None
    
    df = pd.read_csv(sentiment_file)
    df['date'] = pd.to_datetime(df['date'])
    
    print(f"✅ Loaded sentiment data")
    print(f"   Records: {len(df)}")
    print(f"   Features: {len(df.columns) - 1}")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Show available sentiment columns
    sentiment_cols = [col for col in df.columns if col != 'date']
    print(f"\n📋 Available sentiment features:")
    for col in sentiment_cols:
        print(f"   • {col}")
    
    return df

def engineer_sentiment_features(df_sentiment):
    """Create advanced sentiment features"""
    print("\n" + "="*60)
    print("🔧 ENGINEERING ADVANCED SENTIMENT FEATURES")
    print("="*60)
    
    df = df_sentiment.copy()
    df = df.sort_values('date').reset_index(drop=True)
    
    # 1. Fear & Greed momentum
    if 'fear_greed_value' in df.columns:
        df['fg_change_1d'] = df['fear_greed_value'].diff()
        df['fg_change_7d'] = df['fear_greed_value'].diff(7)
        df['fg_momentum'] = df['fear_greed_value'].pct_change(7).fillna(0) * 100
        df['fg_volatility'] = df['fear_greed_value'].rolling(14).std().fillna(df['fear_greed_value'].std())
        
        # Fear & Greed regime
        df['fg_regime'] = pd.cut(
            df['fear_greed_value'],
            bins=[0, 25, 45, 55, 75, 100],
            labels=['extreme_fear', 'fear', 'neutral', 'greed', 'extreme_greed']
        )
        df['fg_regime'] = df['fg_regime'].astype(str)
        
        # One-hot encode regime
        regime_dummies = pd.get_dummies(df['fg_regime'], prefix='fg')
        df = pd.concat([df, regime_dummies], axis=1)
        
        print("✅ Created Fear & Greed features:")
        print("   • fg_change_1d, fg_change_7d")
        print("   • fg_momentum, fg_volatility")
        print("   • fg_regime (5 categories)")
    
    # 2. News sentiment features
    if 'news_sentiment' in df.columns:
        df['news_sentiment_sma7'] = df['news_sentiment'].rolling(7).mean()
        df['news_sentiment_change'] = df['news_sentiment'].diff()
        df['news_momentum'] = df['news_sentiment'].diff(7)
        
        print("✅ Created News sentiment features:")
        print("   • news_sentiment_sma7")
        print("   • news_sentiment_change, news_momentum")
    
    # 3. Synthetic sentiment features
    if 'synthetic_sentiment' in df.columns:
        df['synth_sentiment_sma7'] = df['synthetic_sentiment'].rolling(7).mean()
        df['synth_sentiment_sma30'] = df['synthetic_sentiment'].rolling(30).mean()
        df['synth_divergence'] = df['synthetic_sentiment'] - df['synth_sentiment_sma30']
        
        print("✅ Created Synthetic sentiment features:")
        print("   • synth_sentiment_sma7, synth_sentiment_sma30")
        print("   • synth_divergence")
    
    # 4. Cross-sentiment features
    if 'fear_greed_value' in df.columns and 'synthetic_sentiment' in df.columns:
        df['fg_synth_correlation'] = df['fear_greed_value'].rolling(30).corr(df['synthetic_sentiment'])
        df['fg_synth_diff'] = df['fear_greed_value'] - df['synthetic_sentiment']
        
        print("✅ Created Cross-sentiment features:")
        print("   • fg_synth_correlation, fg_synth_diff")
    
    # Drop temporary columns
    df = df.drop(['fg_regime'], axis=1, errors='ignore')
    
    # Fill NaN values
    for col in df.columns:
        if col != 'date' and df[col].dtype in ['float64', 'int64']:
            if df[col].isna().any():
                # Forward fill first, then backward fill, then use median
                df[col] = df[col].fillna(method='ffill').fillna(method='bfill').fillna(df[col].median())
    
    print(f"\n✅ TOTAL SENTIMENT FEATURES: {len(df.columns) - 1}")
    
    return df

def merge_features_and_sentiment(df_features, df_sentiment):
    """Merge feature dataset with sentiment data"""
    print("\n" + "="*60)
    print("🔗 MERGING FEATURES WITH SENTIMENT")
    print("="*60)
    
    # Remove old dummy sentiment columns
    old_sentiment_cols = ['fear_greed_value', 'trends_score', 'compound_score']
    cols_to_drop = [col for col in old_sentiment_cols if col in df_features.columns]
    
    if cols_to_drop:
        print(f"🗑️ Removing old dummy sentiment columns: {cols_to_drop}")
        df_features = df_features.drop(columns=cols_to_drop)
    
    # Merge on date
    df_merged = pd.merge(
        df_features,
        df_sentiment,
        on='date',
        how='left'
    )
    
    print(f"\n✅ MERGE COMPLETE")
    print(f"   Total records: {len(df_merged)}")
    print(f"   Total features: {len(df_merged.columns) - 1}")  # -1 for date
    
    # Check for missing values
    missing = df_merged.isna().sum()
    if missing.any():
        print(f"\n⚠️ Missing values detected:")
        for col, count in missing[missing > 0].items():
            print(f"   • {col}: {count} ({count/len(df_merged)*100:.1f}%)")
        
        # Fill missing values
        print(f"\n🔄 Filling missing values...")
        for col in df_merged.columns:
            if col != 'date' and df_merged[col].dtype in ['float64', 'int64']:
                if df_merged[col].isna().any():
                    # Use forward fill, backward fill, then median
                    df_merged[col] = df_merged[col].fillna(method='ffill').fillna(method='bfill').fillna(df_merged[col].median())
        
        print("✅ Missing values filled")
    
    return df_merged

def validate_sentiment_quality(df):
    """Validate that sentiment features have real variance"""
    print("\n" + "="*60)
    print("🔍 VALIDATING SENTIMENT QUALITY")
    print("="*60)
    
    sentiment_keywords = ['fear', 'greed', 'sentiment', 'news', 'synth', 'fg_']
    sentiment_cols = [col for col in df.columns if any(kw in col.lower() for kw in sentiment_keywords)]
    
    print(f"📊 Found {len(sentiment_cols)} sentiment features\n")
    
    issues = []
    good_features = []
    
    for col in sentiment_cols:
        if df[col].dtype in ['float64', 'int64']:
            variance = df[col].var()
            unique = df[col].nunique()
            
            # Check for dummy data (zero variance)
            if variance < 0.001:
                print(f"❌ {col}: variance={variance:.6f} (ZERO VARIANCE!)")
                issues.append(col)
            elif variance < 0.1:
                print(f"⚠️ {col}: variance={variance:.4f} (low)")
            else:
                print(f"✅ {col}: variance={variance:.2f}, unique={unique} (GOOD!)")
                good_features.append(col)
    
    print(f"\n📈 QUALITY SUMMARY:")
    print(f"   ✅ Good features: {len(good_features)}")
    print(f"   ⚠️ Issues found: {len(issues)}")
    
    if issues:
        print(f"\n⚠️ Features with issues:")
        for col in issues:
            print(f"   • {col}")
    
    return len(good_features) > 0

def save_output(df, original_file):
    """Save merged dataset"""
    print("\n" + "="*60)
    print("💾 SAVING OUTPUT")
    print("="*60)
    
    # Backup original
    if Path(original_file).exists():
        backup_file = original_file.replace('.csv', '_before_sentiment.csv')
        Path(original_file).rename(backup_file)
        print(f"📦 Backup created: {backup_file}")
    
    # Save new version
    output_file = 'data/processed/bitcoin_complete_features_with_sentiment.csv'
    df.to_csv(output_file, index=False)
    print(f"✅ Saved: {output_file}")
    
    # Also overwrite the standard file for model training
    standard_file = 'data/processed/bitcoin_complete_features.csv'
    df.to_csv(standard_file, index=False)
    print(f"✅ Saved: {standard_file}")
    
    # Generate metadata
    report_dir = Path('reports/phase2c')
    report_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'total_records': len(df),
        'total_features': len(df.columns) - 1,
        'date_range': {
            'start': str(df['date'].min()),
            'end': str(df['date'].max()),
            'days': int((df['date'].max() - df['date'].min()).days)
        },
        'sentiment_features': [col for col in df.columns if any(kw in col.lower() for kw in ['fear', 'greed', 'sentiment', 'news', 'synth', 'fg_'])],
        'feature_list': df.columns.tolist()
    }
    
    report_file = report_dir / 'merge_sentiment_metadata.json'
    with open(report_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"📊 Metadata saved: {report_file}")
    
    # Save feature list
    feature_list_file = report_dir / 'feature_list_with_sentiment.txt'
    with open(feature_list_file, 'w') as f:
        f.write('\n'.join([col for col in df.columns if col != 'date']))
    
    print(f"📋 Feature list saved: {feature_list_file}")
    
    return output_file

def main():
    print("\n" + "="*80)
    print("🚀 MERGE SENTIMENT DATA TO FEATURES - PHASE 2C")
    print("="*80)
    
    # Step 1: Load existing features
    df_features, original_file = load_existing_features()
    if df_features is None:
        return False
    
    # Step 2: Load sentiment data
    df_sentiment = load_sentiment_data()
    if df_sentiment is None:
        return False
    
    # Step 3: Engineer advanced sentiment features
    df_sentiment_enhanced = engineer_sentiment_features(df_sentiment)
    
    # Step 4: Merge
    df_final = merge_features_and_sentiment(df_features, df_sentiment_enhanced)
    
    # Step 5: Validate quality
    is_valid = validate_sentiment_quality(df_final)
    
    if not is_valid:
        print("\n❌ VALIDATION FAILED: Sentiment features have no variance")
        return False
    
    # Step 6: Save output
    output_file = save_output(df_final, original_file)
    
    print("\n" + "="*80)
    print("🎉 SENTIMENT MERGE COMPLETE!")
    print("="*80)
    print(f"\n📊 FINAL DATASET:")
    print(f"   • Records: {len(df_final)}")
    print(f"   • Total features: {len(df_final.columns) - 1}")
    print(f"   • Date range: {df_final['date'].min()} to {df_final['date'].max()}")
    
    print(f"\n📁 OUTPUT FILES:")
    print(f"   • {output_file}")
    print(f"   • data/processed/bitcoin_complete_features.csv")
    print(f"   • reports/phase2c/merge_sentiment_metadata.json")
    
    print("\n📝 NEXT STEPS:")
    print("   1. Re-train binary classification:")
    print("      python scripts/train_binary_classification.py")
    print("   2. Re-run backtesting:")
    print("      python scripts/backtest_binary_strategy.py")
    print("   3. Compare performance vs old model")
    
    print("\n✨ Expected improvements:")
    print("   • Accuracy: 53% → 55-58%")
    print("   • ROC AUC: 0.52 → 0.55-0.60")
    print("   • Win Rate: 62% → 65-70%")
    print("   • More robust in different market conditions")
    
    return True

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)