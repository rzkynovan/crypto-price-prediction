"""
PHASE 2C: REAL-TIME SENTIMENT DATA COLLECTOR
==============================================
Fetch sentiment data dari berbagai sumber gratis:
1. Fear & Greed Index (Alternative.me API)
2. Crypto News Sentiment (CryptoPanic API)
3. Social Media Trends (Google Trends proxy)

Author: AI Assistant
Date: 2024-11-29
"""

import pandas as pd
import numpy as np
import requests
import time
from datetime import datetime, timedelta
import json
import os
from pathlib import Path

class SentimentCollector:
    def __init__(self):
        self.data_dir = Path('data/raw')
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def fetch_fear_greed_index(self, days=365):
        """
        Fetch Fear & Greed Index from Alternative.me
        API: https://api.alternative.me/fng/
        """
        print("="*60)
        print("📊 FETCHING FEAR & GREED INDEX")
        print("="*60)
        
        try:
            url = f"https://api.alternative.me/fng/?limit={days}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'data' not in data:
                print("❌ No data returned from API")
                return None
            
            # Parse data
            records = []
            for item in data['data']:
                records.append({
                    'date': datetime.fromtimestamp(int(item['timestamp'])).strftime('%Y-%m-%d'),
                    'fear_greed_value': float(item['value']),
                    'fear_greed_classification': item['value_classification']
                })
            
            df = pd.DataFrame(records)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            
            # Save
            output_file = self.data_dir / 'fear_greed_index.csv'
            df.to_csv(output_file, index=False)
            
            print(f"✅ Downloaded {len(df)} records")
            print(f"📅 Date range: {df['date'].min()} to {df['date'].max()}")
            print(f"📊 Value range: {df['fear_greed_value'].min():.0f} to {df['fear_greed_value'].max():.0f}")
            print(f"💾 Saved to: {output_file}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error fetching Fear & Greed Index: {str(e)}")
            return None
    
    def fetch_crypto_news_sentiment(self, days=365):
        """
        Fetch crypto news sentiment from CryptoPanic API (free tier)
        API: https://cryptopanic.com/developers/api/
        """
        print("\n" + "="*60)
        print("📰 FETCHING CRYPTO NEWS SENTIMENT")
        print("="*60)
        
        try:
            # CryptoPanic free API (no auth needed for public feed)
            base_url = "https://cryptopanic.com/api/v1/posts/"
            
            # Calculate date range
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            all_posts = []
            
            # Note: Free API has rate limits, so we'll fetch in batches
            print("⚠️ Using free API - limited to recent data")
            
            # Fetch public posts (no auth key needed)
            params = {
                'public': 'true',
                'filter': 'rising',  # or 'hot', 'important'
                'currencies': 'BTC',
                'kind': 'news'
            }
            
            response = requests.get(base_url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                if 'results' in data:
                    for post in data['results']:
                        created_at = datetime.fromisoformat(post['created_at'].replace('Z', '+00:00'))
                        
                        # Calculate sentiment from votes
                        positive = post.get('votes', {}).get('positive', 0)
                        negative = post.get('votes', {}).get('negative', 0)
                        total = positive + negative
                        
                        if total > 0:
                            sentiment_score = (positive - negative) / total
                        else:
                            sentiment_score = 0.0
                        
                        all_posts.append({
                            'date': created_at.strftime('%Y-%m-%d'),
                            'title': post.get('title', ''),
                            'sentiment_score': sentiment_score,
                            'positive_votes': positive,
                            'negative_votes': negative
                        })
                    
                    print(f"✅ Fetched {len(all_posts)} news posts")
                else:
                    print("⚠️ No results in API response")
            else:
                print(f"⚠️ API returned status code: {response.status_code}")
            
            # If we got data, aggregate by day
            if all_posts:
                df_posts = pd.DataFrame(all_posts)
                df_posts['date'] = pd.to_datetime(df_posts['date'])
                
                # Aggregate by day
                df_daily = df_posts.groupby('date').agg({
                    'sentiment_score': 'mean',
                    'positive_votes': 'sum',
                    'negative_votes': 'sum',
                    'title': 'count'
                }).reset_index()
                
                df_daily.columns = ['date', 'news_sentiment', 'news_positive', 'news_negative', 'news_count']
                
                # Save
                output_file = self.data_dir / 'crypto_news_sentiment.csv'
                df_daily.to_csv(output_file, index=False)
                
                print(f"📅 Date range: {df_daily['date'].min()} to {df_daily['date'].max()}")
                print(f"📊 Sentiment range: {df_daily['news_sentiment'].min():.2f} to {df_daily['news_sentiment'].max():.2f}")
                print(f"💾 Saved to: {output_file}")
                
                return df_daily
            else:
                print("⚠️ No news data collected - will use synthetic proxy")
                return None
                
        except Exception as e:
            print(f"❌ Error fetching news sentiment: {str(e)}")
            print("⚠️ Will create synthetic sentiment from price data")
            return None
    
    def create_price_based_sentiment(self, price_file='data/raw/yahoo_finance_btc.csv'):
        """
        Create sentiment proxy from price momentum when API fails
        """
        print("\n" + "="*60)
        print("🔄 CREATING PRICE-BASED SENTIMENT PROXY")
        print("="*60)
        
        try:
            if not os.path.exists(price_file):
                print(f"❌ Price file not found: {price_file}")
                return None
            
            df = pd.read_csv(price_file)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            
            # Calculate momentum-based sentiment
            df['returns_7d'] = df['close'].pct_change(7) * 100
            df['returns_30d'] = df['close'].pct_change(30) * 100
            df['volatility_7d'] = df['close'].pct_change().rolling(7).std() * 100
            
            # Create sentiment score (-1 to 1)
            # Positive returns → positive sentiment
            # Low volatility → higher confidence
            df['momentum_sentiment'] = np.tanh(df['returns_7d'] / 10)  # Normalize to -1 to 1
            df['volatility_fear'] = -np.tanh(df['volatility_7d'] / 5)  # High vol = fear
            
            # Combined sentiment
            df['synthetic_sentiment'] = (df['momentum_sentiment'] + df['volatility_fear']) / 2
            
            # Normalize to 0-100 scale (like Fear & Greed)
            df['synthetic_sentiment'] = ((df['synthetic_sentiment'] + 1) * 50).clip(0, 100)
            
            # Select columns
            df_sentiment = df[['date', 'synthetic_sentiment', 'returns_7d', 'returns_30d', 'volatility_7d']].copy()
            df_sentiment = df_sentiment.dropna()
            
            # Save
            output_file = self.data_dir / 'synthetic_sentiment.csv'
            df_sentiment.to_csv(output_file, index=False)
            
            print(f"✅ Created {len(df_sentiment)} records")
            print(f"📅 Date range: {df_sentiment['date'].min()} to {df_sentiment['date'].max()}")
            print(f"📊 Sentiment range: {df_sentiment['synthetic_sentiment'].min():.1f} to {df_sentiment['synthetic_sentiment'].max():.1f}")
            print(f"💾 Saved to: {output_file}")
            
            return df_sentiment
            
        except Exception as e:
            print(f"❌ Error creating synthetic sentiment: {str(e)}")
            return None
    
    def merge_all_sentiment_sources(self):
        """
        Merge all sentiment sources into one complete dataset
        """
        print("\n" + "="*60)
        print("🔗 MERGING ALL SENTIMENT SOURCES")
        print("="*60)
        
        # Load all available sentiment data
        dfs = []
        
        # 1. Fear & Greed Index
        fg_file = self.data_dir / 'fear_greed_index.csv'
        if fg_file.exists():
            df_fg = pd.read_csv(fg_file)
            df_fg['date'] = pd.to_datetime(df_fg['date'])
            dfs.append(('fear_greed', df_fg))
            print(f"✅ Loaded Fear & Greed: {len(df_fg)} records")
        
        # 2. News Sentiment
        news_file = self.data_dir / 'crypto_news_sentiment.csv'
        if news_file.exists():
            df_news = pd.read_csv(news_file)
            df_news['date'] = pd.to_datetime(df_news['date'])
            dfs.append(('news', df_news))
            print(f"✅ Loaded News Sentiment: {len(df_news)} records")
        
        # 3. Synthetic Sentiment
        synth_file = self.data_dir / 'synthetic_sentiment.csv'
        if synth_file.exists():
            df_synth = pd.read_csv(synth_file)
            df_synth['date'] = pd.to_datetime(df_synth['date'])
            dfs.append(('synthetic', df_synth))
            print(f"✅ Loaded Synthetic Sentiment: {len(df_synth)} records")
        
        if not dfs:
            print("❌ No sentiment data available to merge")
            return None
        
        # Start with the longest dataset
        base_name, df_merged = max(dfs, key=lambda x: len(x[1]))
        print(f"\n📋 Using {base_name} as base dataset ({len(df_merged)} records)")
        
        # Merge other datasets
        for name, df in dfs:
            if name != base_name:
                df_merged = pd.merge(df_merged, df, on='date', how='outer', suffixes=('', f'_{name}'))
                print(f"✅ Merged {name}")
        
        # Sort by date
        df_merged = df_merged.sort_values('date').reset_index(drop=True)
        
        # Forward fill missing values (sentiment changes slowly)
        df_merged = df_merged.fillna(method='ffill').fillna(method='bfill')
        
        # If still have NaN, fill with neutral values
        for col in df_merged.columns:
            if col != 'date' and df_merged[col].isna().any():
                if 'sentiment' in col.lower() or 'fear' in col.lower() or 'greed' in col.lower():
                    df_merged[col] = df_merged[col].fillna(50)  # Neutral
                else:
                    df_merged[col] = df_merged[col].fillna(0)
        
        # Save merged sentiment
        output_file = self.data_dir / 'sentiment_complete.csv'
        df_merged.to_csv(output_file, index=False)
        
        print(f"\n✅ MERGE COMPLETE!")
        print(f"📅 Date range: {df_merged['date'].min()} to {df_merged['date'].max()}")
        print(f"📊 Total records: {len(df_merged)}")
        print(f"📈 Total features: {len(df_merged.columns) - 1}")
        print(f"💾 Saved to: {output_file}")
        
        return df_merged
    
    def generate_report(self, df):
        """
        Generate sentiment data quality report
        """
        print("\n" + "="*60)
        print("📊 SENTIMENT DATA QUALITY REPORT")
        print("="*60)
        
        report_dir = Path('reports/phase2c')
        report_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate statistics
        stats = {
            'total_records': len(df),
            'date_range': {
                'start': str(df['date'].min()),
                'end': str(df['date'].max()),
                'days': (df['date'].max() - df['date'].min()).days
            },
            'features': {},
            'missing_values': {},
            'variance': {}
        }
        
        for col in df.columns:
            if col != 'date':
                # Skip categorical/text columns
                if df[col].dtype in ['object', 'string']:
                    stats['features'][col] = {
                        'type': 'categorical',
                        'unique_values': int(df[col].nunique()),
                        'most_common': str(df[col].mode()[0]) if not df[col].mode().empty else 'N/A'
                    }
                else:
                    stats['features'][col] = {
                        'min': float(df[col].min()),
                        'max': float(df[col].max()),
                        'mean': float(df[col].mean()),
                        'std': float(df[col].std())
                    }
                    stats['variance'][col] = float(df[col].var())
                stats['missing_values'][col] = int(df[col].isna().sum())
        
        # Save report
        report_file = report_dir / 'sentiment_collection_report.json'
        with open(report_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"✅ Report saved to: {report_file}")
        
        # Print summary
        print("\n📋 SUMMARY:")
        print(f"  • Total records: {stats['total_records']}")
        print(f"  • Date range: {stats['date_range']['days']} days")
        print(f"  • Total features: {len(stats['features'])}")
        
        # Check variance
        low_var_features = [col for col, var in stats['variance'].items() if var < 1.0]
        if low_var_features:
            print(f"\n⚠️ WARNING: {len(low_var_features)} features have low variance:")
            for col in low_var_features:
                print(f"    - {col}: {stats['variance'][col]:.4f}")
        else:
            print("\n✅ All features have good variance!")
        
        return stats

def main():
    print("\n" + "="*80)
    print("🚀 CRYPTO SENTIMENT DATA COLLECTOR - PHASE 2C")
    print("="*80)
    print("📅 Target: Collect real sentiment data for better predictions")
    print("="*80)
    
    collector = SentimentCollector()
    
    # Step 1: Fetch Fear & Greed Index (most reliable)
    df_fg = collector.fetch_fear_greed_index(days=1500)  # ~4 years
    
    # Step 2: Try to fetch news sentiment
    df_news = collector.fetch_crypto_news_sentiment(days=365)
    
    # Step 3: Create price-based sentiment proxy
    df_synth = collector.create_price_based_sentiment()
    
    # Step 4: Merge all sources
    df_final = collector.merge_all_sentiment_sources()
    
    if df_final is not None:
        # Step 5: Generate report
        stats = collector.generate_report(df_final)
        
        print("\n" + "="*80)
        print("🎉 SENTIMENT DATA COLLECTION COMPLETE!")
        print("="*80)
        print("\n📁 OUTPUT FILES:")
        print(f"  • data/raw/sentiment_complete.csv")
        print(f"  • reports/phase2c/sentiment_collection_report.json")
        
        print("\n📝 NEXT STEPS:")
        print("  1. Run: python scripts/merge_sentiment_to_features.py")
        print("  2. Re-train models with new sentiment features")
        print("  3. Compare performance vs old dummy sentiment")
        
        return True
    else:
        print("\n❌ FAILED TO COLLECT SENTIMENT DATA")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
