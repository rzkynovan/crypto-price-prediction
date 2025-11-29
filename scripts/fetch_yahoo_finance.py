"""
PHASE 2A - STEP 2: Fetch Yahoo Finance Historical Data
======================================================
Downloads 3+ years of BTC-USD data from Yahoo Finance.
Saves to data/raw/yahoo_finance_btc.csv

Author: AI Assistant for Novan
Date: 2025-11-29
"""

import pandas as pd
import os
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

def main():
    print("="*80)
    print("FETCHING YAHOO FINANCE HISTORICAL DATA")
    print("="*80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Install yfinance if needed
    try:
        import yfinance as yf
    except ImportError:
        print("⚠️  yfinance not installed. Installing now...")
        import subprocess
        subprocess.check_call(['pip', 'install', '-q', 'yfinance'])
        import yfinance as yf
        print("✓ yfinance installed successfully\n")
    
    # Configuration
    symbol = 'BTC-USD'
    end_date = datetime.now()
    start_date = datetime(2022, 1, 1)  # 3+ years
    output_dir = 'data/raw'
    output_file = os.path.join(output_dir, 'yahoo_finance_btc.csv')
    report_dir = 'reports/phase2a'
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    
    print("Configuration:")
    print(f"  Ticker: {symbol}")
    print(f"  Start:  {start_date.strftime('%Y-%m-%d')}")
    print(f"  End:    {end_date.strftime('%Y-%m-%d')}")
    expected_days = (end_date - start_date).days
    print(f"  Expected: ~{expected_days} daily records (3+ years)\n")
    
    # Download data
    print("Downloading data from Yahoo Finance...")
    print("(This may take 30-60 seconds...)\n")
    try:
        btc_data = yf.download(
            symbol, 
            start=start_date.strftime('%Y-%m-%d'), 
            end=end_date.strftime('%Y-%m-%d'),
            progress=False
        )
        print(f"✓ Downloaded {len(btc_data)} records\n")
    except Exception as e:
        print(f"❌ ERROR: Failed to download data")
        print(f"   Error: {str(e)}\n")
        print("Troubleshooting:")
        print("   1. Check internet connection")
        print("   2. Verify Yahoo Finance is accessible")
        print("   3. Try different date range")
        return
    
    # Validate data
    if btc_data.empty:
        print("❌ ERROR: No data downloaded")
        return
    
    print(f"Data range: {btc_data.index.min()} to {btc_data.index.max()}")
    print(f"Columns: {list(btc_data.columns)}\n")
    
    # Process data
    print("Processing data...")
    
    # Reset index to make 'Date' a column
    btc_data_processed = btc_data.reset_index()
    
    # CRITICAL FIX: Flatten MultiIndex columns
    if isinstance(btc_data_processed.columns, pd.MultiIndex):
        # Yahoo Finance returns tuples like ('Close', 'BTC-USD')
        btc_data_processed.columns = btc_data_processed.columns.get_level_values(0)
        print("  ✓ Flattened MultiIndex columns")
    
    # Standardize column names to lowercase
    btc_data_processed.columns = [str(c).lower().replace(' ', '_') for c in btc_data_processed.columns]
    
    # Rename columns to match your schema
    column_mapping = {
        'date': 'date',
        'close': 'price',
        'volume': 'volume',
        'open': 'open',
        'high': 'high',
        'low': 'low'
    }
    
    btc_data_processed = btc_data_processed.rename(columns=column_mapping)
    
    # Select only needed columns
    needed_cols = ['date', 'price', 'volume', 'open', 'high', 'low']
    available_cols = [c for c in needed_cols if c in btc_data_processed.columns]
    btc_data_processed = btc_data_processed[available_cols].copy()
    
    # Add metadata
    btc_data_processed['source'] = 'yahoo_finance'
    
    print(f"  ✓ Processed {len(btc_data_processed)} records")
    print(f"  ✓ Columns: {list(btc_data_processed.columns)}\n")
    
    # Check for missing values
    missing = btc_data_processed.isnull().sum()
    if missing.any() and missing.sum() > 0:
        print("⚠️  Missing values detected:")
        for col, count in missing[missing > 0].items():
            pct = count / len(btc_data_processed) * 100
            print(f"   - {col}: {count} ({pct:.2f}%)")
        print()
    else:
        print("✓ No missing values\n")
    
    # Save data
    print(f"Saving data to: {output_file}")
    btc_data_processed.to_csv(output_file, index=False)
    print(f"✓ Saved {len(btc_data_processed)} records\n")
    
    # Calculate statistics
    stats = {
        'symbol': symbol,
        'records': len(btc_data_processed),
        'date_range': {
            'start': str(btc_data_processed['date'].min()),
            'end': str(btc_data_processed['date'].max()),
            'days': len(btc_data_processed)
        },
        'price_stats': {
            'min': float(btc_data_processed['price'].min()),
            'max': float(btc_data_processed['price'].max()),
            'mean': float(btc_data_processed['price'].mean()),
            'std': float(btc_data_processed['price'].std())
        },
        'volume_stats': {
            'min': float(btc_data_processed['volume'].min()),
            'max': float(btc_data_processed['volume'].max()),
            'mean': float(btc_data_processed['volume'].mean())
        },
        'missing_values': {str(k): int(v) for k, v in missing.items()},
        'downloaded_at': datetime.now().isoformat()
    }
    
    # Save metadata
    metadata_file = os.path.join(report_dir, 'yahoo_finance_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"✓ Metadata saved to: {metadata_file}\n")
    
    # Summary
    print("="*80)
    print("YAHOO FINANCE DATA DOWNLOADED SUCCESSFULLY")
    print("="*80)
    print(f"✓ Ticker: {symbol}")
    print(f"✓ Records: {len(btc_data_processed):,}")
    print(f"✓ Date range: {stats['date_range']['start']} to {stats['date_range']['end']}")
    print(f"✓ Price range: ${stats['price_stats']['min']:,.2f} - ${stats['price_stats']['max']:,.2f}")
    print(f"✓ Output file: {output_file}")
    print(f"\nNext step: python scripts/merge_all_data.py")
    print("="*80)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == '__main__':
    main()
