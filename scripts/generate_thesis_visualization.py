"""
GENERATE THESIS VISUALIZATIONS
===============================
Script untuk membuat semua visualisasi yang dibutuhkan untuk laporan skripsi dan README.

Author: Novan
Date: 2025-11-29
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class ThesisVisualizationGenerator:
    """Generate all visualizations needed for thesis and README"""
    
    def __init__(self):
        self.output_dir = Path('reports/thesis_visualizations')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.data_dir = Path('data')
        self.reports_dir = Path('reports')
        
    def generate_all(self):
        """Generate all 7 required visualizations"""
        print("="*80)
        print("🎨 GENERATING THESIS VISUALIZATIONS")
        print("="*80)
        
        # GAMBAR 1.1: Bitcoin Price Volatility Chart (2022-2025)
        print("\n1️⃣ Generating GAMBAR 1.1: Bitcoin Price Volatility...")
        self.generate_bitcoin_price_chart()
        
        # GAMBAR 2.1: Technical Indicators Visualization
        print("\n2️⃣ Generating GAMBAR 2.1: Technical Indicators...")
        self.generate_technical_indicators()
        
        # GAMBAR 2.2: Fear & Greed Distribution
        print("\n3️⃣ Generating GAMBAR 2.2: Fear & Greed Distribution...")
        self.generate_fear_greed_distribution()
        
        # GAMBAR 2.3: Research Framework Flowchart
        print("\n4️⃣ Generating GAMBAR 2.3: Research Framework...")
        self.generate_research_framework()
        
        # GAMBAR 3.1: XGBoost Feature Importance (already exists, copy it)
        print("\n5️⃣ Copying GAMBAR 3.1: Feature Importance...")
        self.copy_feature_importance()
        
        # GAMBAR 3.2: Detailed Methodology Flowchart
        print("\n6️⃣ Generating GAMBAR 3.2: Methodology Flowchart...")
        self.generate_methodology_flowchart()
        
        # GAMBAR 3.3: Model Performance Comparison (already exists, copy it)
        print("\n7️⃣ Copying GAMBAR 3.3: Model Performance...")
        self.copy_model_performance()
        
        print("\n" + "="*80)
        print("✅ ALL VISUALIZATIONS GENERATED!")
        print("="*80)
        print(f"\n📁 Output directory: {self.output_dir}")
        print("\n📋 Files created:")
        for file in sorted(self.output_dir.glob("*.png")):
            print(f"  ✓ {file.name}")
    
    def generate_bitcoin_price_chart(self):
        """
        GAMBAR 1.1: Bitcoin Price Volatility Chart (2022-2025)
        Shows bear market 2022 and bull market 2024-2025
        """
        try:
            # Load data
            df = pd.read_csv('data/raw/yahoo_finance_btc.csv')
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            
            # Create figure
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[3, 1])
            
            # Plot 1: Price with regime highlights
            ax1.plot(df['date'], df['price'], linewidth=2, color='#2E86AB', label='Bitcoin Price')
            
            # Highlight bear market 2022
            bear_mask = (df['date'] >= '2022-01-01') & (df['date'] <= '2022-12-31')
            ax1.fill_between(df[bear_mask]['date'], 
                            df[bear_mask]['price'].min(), 
                            df[bear_mask]['price'].max(),
                            alpha=0.3, color='red', label='Bear Market 2022 (-65.30%)')
            
            # Highlight bull market 2024-2025
            bull_mask = (df['date'] >= '2024-11-05') & (df['date'] <= '2025-11-28')
            ax1.fill_between(df[bull_mask]['date'], 
                            df[bull_mask]['price'].min(), 
                            df[bull_mask]['price'].max(),
                            alpha=0.3, color='green', label='Bull Market 2024-2025 (+31.60%)')
            
            # Annotations
            ax1.axhline(y=df['price'].max(), color='green', linestyle='--', alpha=0.5)
            ax1.text(df['date'].iloc[-100], df['price'].max()*1.02, 
                    f"ATH: ${df['price'].max():,.0f}", fontsize=10, color='green')
            
            ax1.axhline(y=df['price'].min(), color='red', linestyle='--', alpha=0.5)
            ax1.text(df['date'].iloc[100], df['price'].min()*0.95, 
                    f"Bottom: ${df['price'].min():,.0f}", fontsize=10, color='red')
            
            ax1.set_title('Bitcoin Price Volatility (2022-2025)\nBear Market vs Bull Market', 
                         fontsize=16, fontweight='bold', pad=20)
            ax1.set_xlabel('Date', fontsize=12)
            ax1.set_ylabel('Price (USD)', fontsize=12)
            ax1.legend(loc='upper left', fontsize=10)
            ax1.grid(True, alpha=0.3)
            ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
            
            # Plot 2: Daily returns
            df['returns'] = df['price'].pct_change() * 100
            ax2.bar(df['date'], df['returns'], width=1, 
                   color=['red' if x < 0 else 'green' for x in df['returns']],
                   alpha=0.6)
            ax2.set_title('Daily Returns (%)', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Date', fontsize=10)
            ax2.set_ylabel('Return (%)', fontsize=10)
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save
            output_file = self.output_dir / 'GAMBAR_1.1_Bitcoin_Price_Volatility.png'
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ Saved: {output_file}")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
    
    def generate_technical_indicators(self):
        """
        GAMBAR 2.1: Technical Indicators Visualization
        Shows RSI, Bollinger Bands, MACD on sample period
        """
        try:
            # Load processed data
            df = pd.read_csv('data/processed/bitcoin_complete_features_with_sentiment.csv')
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            
            # Select last 90 days for clarity
            df_sample = df.tail(90).copy()
            
            # Create figure with 4 subplots
            fig, axes = plt.subplots(4, 1, figsize=(14, 12), height_ratios=[2, 1, 1, 1])
            
            # Plot 1: Price with Bollinger Bands
            ax1 = axes[0]
            ax1.plot(df_sample['date'], df_sample['price'], linewidth=2, 
                    color='#2E86AB', label='Price')
            ax1.plot(df_sample['date'], df_sample['bb_upper'], linewidth=1, 
                    color='red', linestyle='--', alpha=0.7, label='BB Upper')
            ax1.plot(df_sample['date'], df_sample['bb_middle'], linewidth=1, 
                    color='gray', linestyle='--', alpha=0.7, label='BB Middle (SMA 20)')
            ax1.plot(df_sample['date'], df_sample['bb_lower'], linewidth=1, 
                    color='green', linestyle='--', alpha=0.7, label='BB Lower')
            ax1.fill_between(df_sample['date'], df_sample['bb_lower'], df_sample['bb_upper'], 
                            alpha=0.1, color='blue')
            ax1.set_title('Price with Bollinger Bands', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Price (USD)', fontsize=10)
            ax1.legend(loc='best', fontsize=9)
            ax1.grid(True, alpha=0.3)
            ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
            
            # Plot 2: RSI
            ax2 = axes[1]
            ax2.plot(df_sample['date'], df_sample['rsi'], linewidth=2, color='purple')
            ax2.axhline(y=70, color='red', linestyle='--', alpha=0.7, label='Overbought (70)')
            ax2.axhline(y=30, color='green', linestyle='--', alpha=0.7, label='Oversold (30)')
            ax2.fill_between(df_sample['date'], 30, 70, alpha=0.1, color='gray')
            ax2.set_title('Relative Strength Index (RSI)', fontsize=12, fontweight='bold')
            ax2.set_ylabel('RSI', fontsize=10)
            ax2.set_ylim(0, 100)
            ax2.legend(loc='best', fontsize=9)
            ax2.grid(True, alpha=0.3)
            
            # Plot 3: MACD
            ax3 = axes[2]
            ax3.plot(df_sample['date'], df_sample['macd'], linewidth=2, 
                    color='blue', label='MACD')
            ax3.plot(df_sample['date'], df_sample['macd_signal'], linewidth=2, 
                    color='red', label='Signal')
            ax3.bar(df_sample['date'], df_sample['macd_diff'], 
                   color=['green' if x > 0 else 'red' for x in df_sample['macd_diff']],
                   alpha=0.3, label='MACD Histogram')
            ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax3.set_title('MACD (Moving Average Convergence Divergence)', 
                         fontsize=12, fontweight='bold')
            ax3.set_ylabel('MACD', fontsize=10)
            ax3.legend(loc='best', fontsize=9)
            ax3.grid(True, alpha=0.3)
            
            # Plot 4: Volume
            ax4 = axes[3]
            ax4.bar(df_sample['date'], df_sample['volume'], 
                   color='steelblue', alpha=0.6)
            ax4.set_title('Trading Volume', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Date', fontsize=10)
            ax4.set_ylabel('Volume', fontsize=10)
            ax4.grid(True, alpha=0.3)
            ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e9:.1f}B'))
            
            plt.suptitle('Technical Indicators Example (Last 90 Days)', 
                        fontsize=16, fontweight='bold', y=1.00)
            plt.tight_layout()
            
            # Save
            output_file = self.output_dir / 'GAMBAR_2.1_Technical_Indicators.png'
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ Saved: {output_file}")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
    
    def generate_fear_greed_distribution(self):
        """
        GAMBAR 2.2: Fear & Greed Index Distribution Histogram
        """
        try:
            # Load sentiment data
            df = pd.read_csv('data/raw/fear_greed_index.csv')
            df['date'] = pd.to_datetime(df['date'])
            
            # Create figure
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
            
            # Plot 1: Histogram
            ax1.hist(df['fear_greed_value'], bins=50, color='steelblue', 
                    edgecolor='black', alpha=0.7)
            
            # Add regime zones
            ax1.axvspan(0, 25, alpha=0.2, color='red', label='Extreme Fear (0-25)')
            ax1.axvspan(25, 45, alpha=0.2, color='orange', label='Fear (25-45)')
            ax1.axvspan(45, 55, alpha=0.2, color='gray', label='Neutral (45-55)')
            ax1.axvspan(55, 75, alpha=0.2, color='lightgreen', label='Greed (55-75)')
            ax1.axvspan(75, 100, alpha=0.2, color='green', label='Extreme Greed (75-100)')
            
            ax1.axvline(df['fear_greed_value'].mean(), color='red', 
                       linestyle='--', linewidth=2, label=f'Mean: {df["fear_greed_value"].mean():.1f}')
            ax1.axvline(df['fear_greed_value'].median(), color='blue', 
                       linestyle='--', linewidth=2, label=f'Median: {df["fear_greed_value"].median():.1f}')
            
            ax1.set_title('Fear & Greed Index Distribution (2018-2025)', 
                         fontsize=14, fontweight='bold')
            ax1.set_xlabel('Fear & Greed Index Value', fontsize=12)
            ax1.set_ylabel('Frequency', fontsize=12)
            ax1.legend(loc='upper left', fontsize=9)
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Plot 2: Time series
            ax2.plot(df['date'], df['fear_greed_value'], linewidth=1, 
                    color='steelblue', alpha=0.7)
            ax2.fill_between(df['date'], 0, df['fear_greed_value'], 
                            where=(df['fear_greed_value'] < 25), 
                            alpha=0.3, color='red', label='Extreme Fear')
            ax2.fill_between(df['date'], 0, df['fear_greed_value'], 
                            where=(df['fear_greed_value'] > 75), 
                            alpha=0.3, color='green', label='Extreme Greed')
            
            ax2.axhline(y=50, color='gray', linestyle='--', linewidth=1, alpha=0.7)
            ax2.set_title('Fear & Greed Index Over Time', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Date', fontsize=12)
            ax2.set_ylabel('Fear & Greed Index', fontsize=12)
            ax2.set_ylim(0, 100)
            ax2.legend(loc='best', fontsize=9)
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save
            output_file = self.output_dir / 'GAMBAR_2.2_Fear_Greed_Distribution.png'
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ Saved: {output_file}")
            
            # Print statistics
            print(f"    • Total records: {len(df)}")
            print(f"    • Date range: {df['date'].min()} to {df['date'].max()}")
            print(f"    • Mean: {df['fear_greed_value'].mean():.2f}")
            print(f"    • Median: {df['fear_greed_value'].median():.2f}")
            print(f"    • Min: {df['fear_greed_value'].min():.0f}")
            print(f"    • Max: {df['fear_greed_value'].max():.0f}")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
    
    def generate_research_framework(self):
        """
        GAMBAR 2.3: Research Framework Flowchart
        Simple text-based flowchart (can be enhanced with graphviz)
        """
        try:
            fig, ax = plt.subplots(figsize=(12, 14))
            ax.axis('off')
            
            # Define boxes
            boxes = [
                {'y': 0.95, 'text': 'START\nResearch Problem', 'color': '#FF6B6B'},
                {'y': 0.85, 'text': 'PHASE 1\nData Collection\n• Yahoo Finance API\n• Fear & Greed API', 'color': '#4ECDC4'},
                {'y': 0.73, 'text': 'PHASE 2\nData Preprocessing\n• Merge data sources\n• Handle missing values\n• Feature scaling', 'color': '#4ECDC4'},
                {'y': 0.61, 'text': 'PHASE 3\nFeature Engineering\n• 25 Technical indicators\n• 6 Lagged features\n• 9 Temporal features\n• 11 Sentiment features', 'color': '#4ECDC4'},
                {'y': 0.47, 'text': 'PHASE 4\nModel Training\n• XGBoost\n• Random Forest\n• Logistic Regression\n• 5-Fold CV', 'color': '#95E1D3'},
                {'y': 0.33, 'text': 'PHASE 5\nBacktesting\n• Trading simulation\n• Performance metrics\n• Risk analysis', 'color': '#95E1D3'},
                {'y': 0.21, 'text': 'PHASE 6\nRegime Analysis\n• Bear market test\n• Bull market test\n• Comparison', 'color': '#95E1D3'},
                {'y': 0.09, 'text': 'PHASE 7\nConclusions\n• Sentiment is regime-dependent\n• +2,092% (bear) vs +8% (bull)', 'color': '#F38181'},
            ]
            
            # Draw boxes and arrows
            for i, box in enumerate(boxes):
                # Draw box
                rect = plt.Rectangle((0.15, box['y']-0.05), 0.7, 0.09, 
                                    facecolor=box['color'], edgecolor='black', 
                                    linewidth=2, alpha=0.8)
                ax.add_patch(rect)
                
                # Add text
                ax.text(0.5, box['y'], box['text'], 
                       ha='center', va='center', fontsize=10, 
                       fontweight='bold', color='white')
                
                # Draw arrow (except for last box)
                if i < len(boxes) - 1:
                    ax.arrow(0.5, box['y']-0.06, 0, -0.03, 
                            head_width=0.03, head_length=0.01, 
                            fc='black', ec='black', linewidth=2)
            
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title('Research Framework: Data Collection to Conclusions', 
                        fontsize=16, fontweight='bold', pad=20)
            
            plt.tight_layout()
            
            # Save
            output_file = self.output_dir / 'GAMBAR_2.3_Research_Framework.png'
            plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"  ✓ Saved: {output_file}")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
    
    def copy_feature_importance(self):
        """
        GAMBAR 3.1: Copy existing feature importance chart
        """
        try:
            source = Path('reports/phase2b/binary_feature_importance.png')
            destination = self.output_dir / 'GAMBAR_3.1_Feature_Importance.png'
            
            if source.exists():
                import shutil
                shutil.copy(source, destination)
                print(f"  ✓ Copied: {destination}")
            else:
                print(f"  ⚠️ Source not found: {source}")
                print("    Run train_binary_classification.py first to generate this chart")
                
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
    
    def generate_methodology_flowchart(self):
        """
        GAMBAR 3.2: Detailed Methodology Flowchart (9 phases)
        """
        try:
            fig, ax = plt.subplots(figsize=(14, 16))
            ax.axis('off')
            
            # Define detailed phases
            phases = [
                {'y': 0.97, 'text': 'PHASE 1: Data Collection\n• Yahoo Finance: 1,428 records\n• Fear & Greed: 2,855 records\n• Duration: 1 week', 'color': '#FF6B6B'},
                {'y': 0.88, 'text': 'PHASE 2: Data Merge & Preprocessing\n• Merge price + sentiment\n• Handle missing values\n• Date alignment\n• Duration: 1 week', 'color': '#4ECDC4'},
                {'y': 0.78, 'text': 'PHASE 3: Feature Engineering\n• Technical: 25 features\n• Lagged: 6 features\n• Temporal: 9 features\n• Sentiment: 11 features\n• Total: 55 features\n• Duration: 1 week', 'color': '#4ECDC4'},
                {'y': 0.66, 'text': 'PHASE 4: Train/Test Split\n• Train: 1,039 records (2022-2024)\n• Test: 260 records (2024-2025)\n• Method: TimeSeriesSplit\n• Ratio: 80/20', 'color': '#95E1D3'},
                {'y': 0.56, 'text': 'PHASE 5: Model Training\n• XGBoost: 53.08% accuracy\n• Random Forest: 49.23%\n• Logistic Reg: 48.46%\n• Cross-validation: 5-fold\n• Duration: 2 days', 'color': '#95E1D3'},
                {'y': 0.45, 'text': 'PHASE 6: Model Selection\n• Best: XGBoost\n• Accuracy: 53.08%\n• Win Rate: 62.07%\n• ROC AUC: 0.5237', 'color': '#95E1D3'},
                {'y': 0.35, 'text': 'PHASE 7: Backtesting\n• Period: 2024-11-05 to 2025-11-28\n• Total trades: 29\n• Win rate: 62.07%\n• Return: -0.65%\n• Duration: 1 day', 'color': '#F9CA24'},
                {'y': 0.24, 'text': 'PHASE 8: Regime Analysis\n• Bear 2022: +2,092%\n• Bull 2024-2025: +8.17%\n• Sentiment correlation analysis\n• Duration: 2 days', 'color': '#F9CA24'},
                {'y': 0.13, 'text': 'PHASE 9: Statistical Testing\n• H0: Sentiment same across regimes\n• H1: Sentiment regime-dependent\n• Result: H0 REJECTED ✓\n• Conclusion: Adaptive strategy needed', 'color': '#F38181'},
                {'y': 0.03, 'text': 'END\nThesis Documentation & Report', 'color': '#F38181'},
            ]
            
            # Draw phases
            for i, phase in enumerate(phases):
                # Draw box
                rect = plt.Rectangle((0.1, phase['y']-0.045), 0.8, 0.085, 
                                    facecolor=phase['color'], edgecolor='black', 
                                    linewidth=2, alpha=0.8)
                ax.add_patch(rect)
                
                # Add text
                ax.text(0.5, phase['y'], phase['text'], 
                       ha='center', va='center', fontsize=9, 
                       fontweight='bold', color='white')
                
                # Draw arrow
                if i < len(phases) - 1:
                    ax.arrow(0.5, phase['y']-0.05, 0, -0.03, 
                            head_width=0.04, head_length=0.008, 
                            fc='black', ec='black', linewidth=2.5)
            
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title('Detailed Research Methodology: 9-Phase Pipeline', 
                        fontsize=18, fontweight='bold', pad=20)
            
            # Add timeline
            ax.text(0.95, 0.5, 'Total\nDuration:\n~4 weeks', 
                   ha='right', va='center', fontsize=11, 
                   fontweight='bold', color='darkred',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            plt.tight_layout()
            
            # Save
            output_file = self.output_dir / 'GAMBAR_3.2_Methodology_Flowchart.png'
            plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"  ✓ Saved: {output_file}")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
    
    def copy_model_performance(self):
        """
        GAMBAR 3.3: Copy existing confusion matrix or ROC curve
        """
        try:
            # Try to copy confusion matrix first
            source = Path('reports/phase2b/binary_confusion_matrices.png')
            destination = self.output_dir / 'GAMBAR_3.3_Model_Performance.png'
            
            if source.exists():
                import shutil
                shutil.copy(source, destination)
                print(f"  ✓ Copied: {destination}")
            else:
                # Try ROC curve
                source = Path('reports/phase2b/binary_roc_curves.png')
                if source.exists():
                    import shutil
                    shutil.copy(source, destination)
                    print(f"  ✓ Copied: {destination}")
                else:
                    print(f"  ⚠️ Source not found: {source}")
                    print("    Run train_binary_classification.py first")
                    
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")

def main():
    """Main execution"""
    generator = ThesisVisualizationGenerator()
    generator.generate_all()
    
    print("\n" + "="*80)
    print("🎉 VISUALIZATION GENERATION COMPLETE!")
    print("="*80)
    print("\n📋 Next steps:")
    print("  1. Review all images in: reports/thesis_visualizations/")
    print("  2. Insert images into thesis document (Word/LaTeX)")
    print("  3. Insert images into README.md")
    print("  4. Update image captions if needed")
    print("\n✨ All visualizations are publication-ready (300 DPI)")

if __name__ == "__main__":
    main()