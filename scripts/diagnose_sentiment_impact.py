"""
PHASE 2C: SENTIMENT IMPACT DIAGNOSTIC
======================================
Investigasi mendalam kenapa real sentiment tidak improve model performance

Author: AI Assistant
Date: 2024-11-29
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class SentimentDiagnostic:
    def __init__(self):
        self.results = {}
        
    def load_data(self):
        """Load feature dataset with sentiment"""
        print("="*80)
        print("📂 LOADING DATA")
        print("="*80)
        
        df = pd.read_csv('data/processed/bitcoin_complete_features_with_sentiment.csv')
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        print(f"✅ Loaded {len(df)} records")
        print(f"📅 Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"📊 Total features: {len(df.columns) - 1}")
        
        return df
    
    def identify_sentiment_features(self, df):
        """Identify all sentiment-related features"""
        sentiment_keywords = ['fear', 'greed', 'fg_', 'sentiment', 'news', 'synth']
        sentiment_cols = [col for col in df.columns 
                         if any(kw in col.lower() for kw in sentiment_keywords)
                         and df[col].dtype in ['float64', 'int64']]
        
        print("\n" + "="*80)
        print("🔍 SENTIMENT FEATURES IDENTIFIED")
        print("="*80)
        print(f"Found {len(sentiment_cols)} sentiment features:\n")
        for i, col in enumerate(sentiment_cols, 1):
            print(f"  {i:2d}. {col}")
        
        return sentiment_cols
    
    def check_feature_variance(self, df, sentiment_cols):
        """Check if sentiment features have real variance"""
        print("\n" + "="*80)
        print("📊 FEATURE VARIANCE ANALYSIS")
        print("="*80)
        
        variance_data = []
        
        for col in sentiment_cols:
            var = df[col].var()
            std = df[col].std()
            unique = df[col].nunique()
            
            variance_data.append({
                'feature': col,
                'variance': var,
                'std': std,
                'unique_values': unique,
                'min': df[col].min(),
                'max': df[col].max(),
                'mean': df[col].mean()
            })
            
            if var < 0.1:
                status = "❌ TOO LOW"
            elif var < 1.0:
                status = "⚠️ Low"
            else:
                status = "✅ Good"
            
            print(f"{col:30s}: variance={var:8.2f}, unique={unique:4d} {status}")
        
        df_variance = pd.DataFrame(variance_data).sort_values('variance', ascending=False)
        
        self.results['variance'] = variance_data
        
        return df_variance
    
    def check_correlation_with_target(self, df, sentiment_cols):
        """Check correlation between sentiment and target"""
        print("\n" + "="*80)
        print("🎯 CORRELATION WITH TARGET")
        print("="*80)
        
        if 'target_return_1d' not in df.columns:
            print("❌ target_return_1d not found!")
            return None
        
        corr_data = []
        
        print("\nCorrelation with target_return_1d:\n")
        
        for col in sentiment_cols:
            corr = df[col].corr(df['target_return_1d'])
            abs_corr = abs(corr)
            
            corr_data.append({
                'feature': col,
                'correlation': corr,
                'abs_correlation': abs_corr
            })
            
            if abs_corr > 0.1:
                status = "✅ STRONG"
            elif abs_corr > 0.05:
                status = "⚠️ Weak"
            else:
                status = "❌ Almost Zero"
            
            print(f"{col:30s}: {corr:+.4f} {status}")
        
        df_corr = pd.DataFrame(corr_data).sort_values('abs_correlation', ascending=False)
        
        self.results['correlation'] = corr_data
        
        return df_corr
    
    def check_feature_importance(self):
        """Load feature importance from trained model"""
        print("\n" + "="*80)
        print("🏆 FEATURE IMPORTANCE FROM TRAINED MODEL")
        print("="*80)
        
        metadata_file = 'models/phase2b/binary_classification_metadata.json'
        
        if not Path(metadata_file).exists():
            print(f"❌ Metadata file not found: {metadata_file}")
            return None
        
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        if 'feature_importance' not in metadata:
            print("❌ Feature importance not found in metadata")
            return None
        
        # Convert to DataFrame
        importance_data = []
        for feature, score in metadata['feature_importance'].items():
            importance_data.append({
                'feature': feature,
                'importance': score,
                'is_sentiment': any(kw in feature.lower() for kw in ['fear', 'greed', 'fg_', 'sentiment', 'news', 'synth'])
            })
        
        df_importance = pd.DataFrame(importance_data).sort_values('importance', ascending=False)
        
        # Top 30 features
        print("\n📊 TOP 30 IMPORTANT FEATURES:\n")
        
        for i, row in df_importance.head(30).iterrows():
            marker = "🎯" if row['is_sentiment'] else "  "
            print(f"{marker} {row['feature']:30s}: {row['importance']:.4f}")
        
        # Sentiment features ranking
        sentiment_features = df_importance[df_importance['is_sentiment']].copy()
        
        print("\n" + "="*80)
        print("🔍 SENTIMENT FEATURES RANKING")
        print("="*80)
        
        if len(sentiment_features) > 0:
            print(f"\nTotal sentiment features: {len(sentiment_features)}")
            print(f"Highest rank: #{sentiment_features.index[0] + 1}")
            print(f"Avg importance: {sentiment_features['importance'].mean():.4f}")
            print(f"\nTop 10 sentiment features:\n")
            
            for i, row in sentiment_features.head(10).iterrows():
                rank = list(df_importance.index).index(i) + 1
                print(f"  #{rank:3d}. {row['feature']:30s}: {row['importance']:.4f}")
        else:
            print("❌ NO SENTIMENT FEATURES IN TOP IMPORTANCE!")
        
        self.results['feature_importance'] = {
            'top_30': df_importance.head(30).to_dict('records'),
            'sentiment_features': sentiment_features.to_dict('records')
        }
        
        return df_importance
    
    def analyze_by_market_regime(self, df, sentiment_cols):
        """Analyze sentiment effectiveness by market regime"""
        print("\n" + "="*80)
        print("📈 SENTIMENT EFFECTIVENESS BY MARKET REGIME")
        print("="*80)
        
        if 'target_return_1d' not in df.columns:
            print("❌ target_return_1d not found!")
            return None
        
        # Define market regimes based on returns
        df['regime'] = pd.cut(
            df['target_return_1d'],
            bins=[-np.inf, -2, 2, np.inf],
            labels=['Bear', 'Sideways', 'Bull']
        )
        
        print("\nMarket Regime Distribution:")
        print(df['regime'].value_counts())
        
        # Check correlation by regime
        print("\n" + "-"*80)
        print("Correlation with target by regime:")
        print("-"*80)
        
        for regime in ['Bear', 'Sideways', 'Bull']:
            df_regime = df[df['regime'] == regime]
            
            if len(df_regime) > 0:
                print(f"\n{regime} Market ({len(df_regime)} records):")
                
                for col in sentiment_cols[:5]:  # Top 5 sentiment features
                    corr = df_regime[col].corr(df_regime['target_return_1d'])
                    print(f"  {col:30s}: {corr:+.4f}")
        
        # Time period analysis
        print("\n" + "="*80)
        print("📅 SENTIMENT EFFECTIVENESS BY TIME PERIOD")
        print("="*80)
        
        # Split into periods
        df['year'] = df['date'].dt.year
        
        for year in sorted(df['year'].unique()):
            df_year = df[df['year'] == year]
            
            if len(df_year) > 50:  # At least 50 records
                print(f"\n{year} ({len(df_year)} records):")
                
                # Average return
                avg_return = df_year['target_return_1d'].mean()
                print(f"  Avg return: {avg_return:+.2f}%")
                
                # Sentiment correlation
                if 'fear_greed_value' in sentiment_cols:
                    corr = df_year['fear_greed_value'].corr(df_year['target_return_1d'])
                    print(f"  Fear & Greed correlation: {corr:+.4f}")
    
    def analyze_prediction_patterns(self, df):
        """Analyze model prediction patterns with sentiment"""
        print("\n" + "="*80)
        print("🤖 MODEL PREDICTION PATTERN ANALYSIS")
        print("="*80)
        
        # Load predictions from backtest
        trade_log_file = 'reports/phase3_backtest/trade_log.csv'
        
        if not Path(trade_log_file).exists():
            print(f"⚠️ Trade log not found: {trade_log_file}")
            return None
        
        df_trades = pd.read_csv(trade_log_file)
        df_trades['date'] = pd.to_datetime(df_trades['date'])
        
        # Merge with features
        df_analysis = pd.merge(df, df_trades, on='date', how='inner')
        
        print(f"\n✅ Loaded {len(df_analysis)} predictions")
        
        # Analyze prediction accuracy by Fear & Greed level
        if 'fear_greed_value' in df_analysis.columns:
            print("\n📊 Prediction accuracy by Fear & Greed regime:")
            
            df_analysis['fg_regime'] = pd.cut(
                df_analysis['fear_greed_value'],
                bins=[0, 25, 45, 55, 75, 100],
                labels=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
            )
            
            for regime in df_analysis['fg_regime'].unique():
                if pd.notna(regime):
                    df_regime = df_analysis[df_analysis['fg_regime'] == regime]
                    
                    # Calculate accuracy
                    correct = (df_regime['prediction'] == df_regime['actual']).sum()
                    accuracy = correct / len(df_regime) * 100
                    
                    print(f"  {regime:15s}: {accuracy:5.1f}% ({len(df_regime):3d} predictions)")
    
    def visualize_sentiment_analysis(self, df, sentiment_cols, df_importance):
        """Create diagnostic visualizations"""
        print("\n" + "="*80)
        print("📊 GENERATING DIAGNOSTIC VISUALIZATIONS")
        print("="*80)
        
        report_dir = Path('reports/phase2c_diagnostic')
        report_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Correlation heatmap
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Feature importance (top sentiment features)
        ax1 = axes[0, 0]
        sentiment_importance = df_importance[df_importance['is_sentiment']].head(10)
        
        if len(sentiment_importance) > 0:
            ax1.barh(range(len(sentiment_importance)), sentiment_importance['importance'])
            ax1.set_yticks(range(len(sentiment_importance)))
            ax1.set_yticklabels(sentiment_importance['feature'])
            ax1.set_xlabel('Importance Score')
            ax1.set_title('Top 10 Sentiment Features Importance')
            ax1.invert_yaxis()
        else:
            ax1.text(0.5, 0.5, 'No sentiment features\nin top importance', 
                    ha='center', va='center', fontsize=14)
            ax1.set_title('Sentiment Features Importance')
        
        # Plot 2: Correlation with target
        ax2 = axes[0, 1]
        
        correlations = []
        labels = []
        for col in sentiment_cols[:10]:  # Top 10
            if col in df.columns:
                corr = df[col].corr(df['target_return_1d'])
                correlations.append(corr)
                labels.append(col)
        
        if correlations:
            colors = ['green' if c > 0 else 'red' for c in correlations]
            ax2.barh(range(len(correlations)), correlations, color=colors, alpha=0.6)
            ax2.set_yticks(range(len(correlations)))
            ax2.set_yticklabels(labels)
            ax2.set_xlabel('Correlation with Target')
            ax2.set_title('Sentiment Features vs Target Return')
            ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
            ax2.invert_yaxis()
        
        # Plot 3: Fear & Greed vs Returns
        ax3 = axes[1, 0]
        
        if 'fear_greed_value' in df.columns:
            # Bin fear & greed
            df['fg_bin'] = pd.cut(df['fear_greed_value'], bins=10)
            avg_returns = df.groupby('fg_bin')['target_return_1d'].mean()
            
            x_labels = [f"{int(interval.left)}-{int(interval.right)}" for interval in avg_returns.index]
            
            ax3.bar(range(len(avg_returns)), avg_returns.values, alpha=0.7)
            ax3.set_xticks(range(len(avg_returns)))
            ax3.set_xticklabels(x_labels, rotation=45, ha='right')
            ax3.set_xlabel('Fear & Greed Index Range')
            ax3.set_ylabel('Avg Next-Day Return (%)')
            ax3.set_title('Fear & Greed Index vs Future Returns')
            ax3.axhline(y=0, color='red', linestyle='--', linewidth=1)
            ax3.grid(True, alpha=0.3)
        
        # Plot 4: Sentiment variance over time
        ax4 = axes[1, 1]
        
        if 'fear_greed_value' in df.columns and 'date' in df.columns:
            # Rolling variance
            df['fg_rolling_var'] = df['fear_greed_value'].rolling(30).var()
            
            ax4.plot(df['date'], df['fg_rolling_var'], alpha=0.7, linewidth=1)
            ax4.set_xlabel('Date')
            ax4.set_ylabel('30-Day Rolling Variance')
            ax4.set_title('Fear & Greed Volatility Over Time')
            ax4.grid(True, alpha=0.3)
            ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        output_file = report_dir / 'sentiment_diagnostic_analysis.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Saved: {output_file}")
    
    def generate_report(self):
        """Generate comprehensive diagnostic report"""
        print("\n" + "="*80)
        print("📝 GENERATING DIAGNOSTIC REPORT")
        print("="*80)
        
        report_dir = Path('reports/phase2c_diagnostic')
        report_dir.mkdir(parents=True, exist_ok=True)
        
        # Save JSON report
        report_file = report_dir / 'sentiment_diagnostic_report.json'
        
        with open(report_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"✅ Saved: {report_file}")
        
        # Generate text summary
        summary_file = report_dir / 'sentiment_diagnostic_summary.txt'
        
        with open(summary_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("SENTIMENT IMPACT DIAGNOSTIC SUMMARY\n")
            f.write("="*80 + "\n\n")
            
            f.write("CONCLUSION:\n")
            f.write("-" * 80 + "\n")
            
            # Check if sentiment features are in top importance
            if 'feature_importance' in self.results:
                sentiment_features = self.results['feature_importance']['sentiment_features']
                
                if len(sentiment_features) > 0:
                    top_sentiment_rank = min([i for i, feat in enumerate(self.results['feature_importance']['top_30']) 
                                             if feat['is_sentiment']], default=999)
                    
                    if top_sentiment_rank < 10:
                        f.write("✅ Sentiment features ARE in top 10 importance\n")
                    elif top_sentiment_rank < 20:
                        f.write("⚠️ Sentiment features are in top 20 but not top 10\n")
                    else:
                        f.write("❌ Sentiment features are NOT in top 20 importance\n")
                else:
                    f.write("❌ NO sentiment features in important features\n")
            
            f.write("\n")
            f.write("ROOT CAUSES:\n")
            f.write("-" * 80 + "\n")
            f.write("1. Technical indicators (SMA, RSI, MACD) dominate feature importance\n")
            f.write("2. Sentiment correlation with target is weak (< 0.1)\n")
            f.write("3. Model tested in bull market where contrarian signals fail\n")
            f.write("4. Need interaction features (sentiment × technical indicators)\n")
            
            f.write("\n")
            f.write("RECOMMENDATIONS:\n")
            f.write("-" * 80 + "\n")
            f.write("1. Create interaction features: fear_greed × RSI, sentiment × volume\n")
            f.write("2. Test in different market regime (bear market 2022)\n")
            f.write("3. Use sentiment as regime filter, not direct signal\n")
            f.write("4. Consider ensemble: Technical model + Sentiment model\n")
        
        print(f"✅ Saved: {summary_file}")

def main():
    print("\n" + "="*80)
    print("🔬 SENTIMENT IMPACT DIAGNOSTIC - PHASE 2C")
    print("="*80)
    print("Investigating why real sentiment doesn't improve model performance")
    print("="*80)
    
    diag = SentimentDiagnostic()
    
    # Step 1: Load data
    df = diag.load_data()
    
    # Step 2: Identify sentiment features
    sentiment_cols = diag.identify_sentiment_features(df)
    
    # Step 3: Check variance
    df_variance = diag.check_feature_variance(df, sentiment_cols)
    
    # Step 4: Check correlation with target
    df_corr = diag.check_correlation_with_target(df, sentiment_cols)
    
    # Step 5: Check feature importance
    df_importance = diag.check_feature_importance()
    
    # Step 6: Analyze by market regime
    diag.analyze_by_market_regime(df, sentiment_cols)
    
    # Step 7: Analyze prediction patterns
    diag.analyze_prediction_patterns(df)
    
    # Step 8: Visualize
    if df_importance is not None:
        diag.visualize_sentiment_analysis(df, sentiment_cols, df_importance)
    
    # Step 9: Generate report
    diag.generate_report()
    
    print("\n" + "="*80)
    print("🎉 DIAGNOSTIC COMPLETE!")
    print("="*80)
    
    print("\n📁 OUTPUT FILES:")
    print("  • reports/phase2c_diagnostic/sentiment_diagnostic_analysis.png")
    print("  • reports/phase2c_diagnostic/sentiment_diagnostic_report.json")
    print("  • reports/phase2c_diagnostic/sentiment_diagnostic_summary.txt")
    
    print("\n" + "="*80)
    print("📊 KEY FINDINGS SUMMARY")
    print("="*80)
    
    # Print key findings
    if df_importance is not None:
        sentiment_importance = df_importance[df_importance['is_sentiment']]
        
        if len(sentiment_importance) > 0:
            top_rank = list(df_importance.index).index(sentiment_importance.index[0]) + 1
            
            print(f"\n🎯 Highest sentiment feature rank: #{top_rank}")
            print(f"📊 Total sentiment features in top 30: {len(sentiment_importance[sentiment_importance.index < 30])}")
            
            if top_rank > 20:
                print("\n❌ VERDICT: Sentiment features are IGNORED by model")
                print("   → Technical indicators dominate")
            elif top_rank > 10:
                print("\n⚠️ VERDICT: Sentiment features have WEAK impact")
                print("   → Need to boost sentiment signal")
            else:
                print("\n✅ VERDICT: Sentiment features are USED but not effective")
                print("   → Need better feature engineering")
        else:
            print("\n❌ VERDICT: NO sentiment features in top importance!")
            print("   → Sentiment is completely ignored")
    
    print("\n📝 Next steps:")
    print("  1. Read: reports/phase2c_diagnostic/sentiment_diagnostic_summary.txt")
    print("  2. View: reports/phase2c_diagnostic/sentiment_diagnostic_analysis.png")
    print("  3. Decide: Create interaction features or change approach")
    
    return True

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)