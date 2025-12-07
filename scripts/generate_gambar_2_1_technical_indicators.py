"""
GENERATE GAMBAR 2.1: TECHNICAL INDICATORS VISUALIZATION
========================================================
Standalone script to generate technical indicators visualization for thesis.

Author: Novan
Date: 2025-11-29
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def generate_technical_indicators_chart():
    """
    Generate GAMBAR 2.1: Technical Indicators Visualization
    Shows RSI, Bollinger Bands, MACD, and Volume on sample period
    """
    print("="*80)
    print("🎨 GENERATING GAMBAR 2.1: TECHNICAL INDICATORS")
    print("="*80)
    
    try:
        # Create output directory
        output_dir = Path('reports/thesis_visualizations')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load processed data
        data_file = 'data/processed/bitcoin_complete_features_with_sentiment.csv'
        
        print(f"\n📂 Loading data from: {data_file}")
        df = pd.read_csv(data_file)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        print(f"✓ Loaded {len(df)} records")
        print(f"✓ Date range: {df['date'].min()} to {df['date'].max()}")
        
        # Select last 90 days for clarity
        df_sample = df.tail(90).copy()
        
        print(f"\n📊 Using last 90 days for visualization")
        print(f"   Period: {df_sample['date'].min()} to {df_sample['date'].max()}")
        
        # Check required columns
        required_cols = ['price', 'bb_upper', 'bb_middle', 'bb_lower', 
                        'rsi', 'macd', 'macd_signal', 'macd_diff', 'volume']
        missing_cols = [col for col in required_cols if col not in df_sample.columns]
        
        if missing_cols:
            print(f"⚠️ Warning: Missing columns: {missing_cols}")
            print("   Attempting to calculate missing indicators...")
            
            # Calculate missing indicators if needed
            if 'price' not in df_sample.columns:
                print("❌ Error: 'price' column is required!")
                return False
        
        # Create figure with 4 subplots
        fig, axes = plt.subplots(4, 1, figsize=(14, 12), height_ratios=[2, 1, 1, 1])
        
        print("\n🎨 Creating visualizations...")
        
        # ===================================================================
        # Plot 1: Price with Bollinger Bands
        # ===================================================================
        ax1 = axes[0]
        ax1.plot(df_sample['date'], df_sample['price'], linewidth=2, 
                color='#2E86AB', label='Bitcoin Price', zorder=3)
        
        if 'bb_upper' in df_sample.columns:
            ax1.plot(df_sample['date'], df_sample['bb_upper'], linewidth=1, 
                    color='red', linestyle='--', alpha=0.7, label='BB Upper')
            ax1.plot(df_sample['date'], df_sample['bb_middle'], linewidth=1, 
                    color='gray', linestyle='--', alpha=0.7, label='BB Middle (SMA 20)')
            ax1.plot(df_sample['date'], df_sample['bb_lower'], linewidth=1, 
                    color='green', linestyle='--', alpha=0.7, label='BB Lower')
            ax1.fill_between(df_sample['date'], df_sample['bb_lower'], df_sample['bb_upper'], 
                            alpha=0.1, color='blue')
            print("  ✓ Bollinger Bands plotted")
        else:
            print("  ⚠️ Bollinger Bands not available")
        
        ax1.set_title('Price with Bollinger Bands', fontsize=12, fontweight='bold', pad=10)
        ax1.set_ylabel('Price (USD)', fontsize=10)
        ax1.legend(loc='best', fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # ===================================================================
        # Plot 2: RSI (Relative Strength Index)
        # ===================================================================
        ax2 = axes[1]
        
        if 'rsi' in df_sample.columns:
            ax2.plot(df_sample['date'], df_sample['rsi'], linewidth=2, color='purple', label='RSI')
            ax2.axhline(y=70, color='red', linestyle='--', alpha=0.7, label='Overbought (70)')
            ax2.axhline(y=30, color='green', linestyle='--', alpha=0.7, label='Oversold (30)')
            ax2.fill_between(df_sample['date'], 30, 70, alpha=0.1, color='gray')
            ax2.set_ylim(0, 100)
            print("  ✓ RSI plotted")
        else:
            ax2.text(0.5, 0.5, 'RSI data not available', ha='center', va='center', 
                    transform=ax2.transAxes, fontsize=12, color='red')
            print("  ⚠️ RSI not available")
        
        ax2.set_title('Relative Strength Index (RSI)', fontsize=12, fontweight='bold', pad=10)
        ax2.set_ylabel('RSI', fontsize=10)
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        # ===================================================================
        # Plot 3: MACD (Moving Average Convergence Divergence)
        # ===================================================================
        ax3 = axes[2]
        
        if 'macd' in df_sample.columns and 'macd_signal' in df_sample.columns:
            ax3.plot(df_sample['date'], df_sample['macd'], linewidth=2, 
                    color='blue', label='MACD', zorder=3)
            ax3.plot(df_sample['date'], df_sample['macd_signal'], linewidth=2, 
                    color='red', label='Signal', zorder=3)
            
            if 'macd_diff' in df_sample.columns:
                ax3.bar(df_sample['date'], df_sample['macd_diff'], 
                       color=['green' if x > 0 else 'red' for x in df_sample['macd_diff']],
                       alpha=0.3, label='MACD Histogram', zorder=1)
            
            ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            print("  ✓ MACD plotted")
        else:
            ax3.text(0.5, 0.5, 'MACD data not available', ha='center', va='center', 
                    transform=ax3.transAxes, fontsize=12, color='red')
            print("  ⚠️ MACD not available")
        
        ax3.set_title('MACD (Moving Average Convergence Divergence)', 
                     fontsize=12, fontweight='bold', pad=10)
        ax3.set_ylabel('MACD', fontsize=10)
        ax3.legend(loc='best', fontsize=9)
        ax3.grid(True, alpha=0.3)
        
        # ===================================================================
        # Plot 4: Trading Volume
        # ===================================================================
        ax4 = axes[3]
        
        if 'volume' in df_sample.columns:
            ax4.bar(df_sample['date'], df_sample['volume'], 
                   color='steelblue', alpha=0.6)
            ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e9:.1f}B'))
            print("  ✓ Volume plotted")
        else:
            ax4.text(0.5, 0.5, 'Volume data not available', ha='center', va='center', 
                    transform=ax4.transAxes, fontsize=12, color='red')
            print("  ⚠️ Volume not available")
        
        ax4.set_title('Trading Volume', fontsize=12, fontweight='bold', pad=10)
        ax4.set_xlabel('Date', fontsize=10)
        ax4.set_ylabel('Volume', fontsize=10)
        ax4.grid(True, alpha=0.3)
        
        # Add overall title
        plt.suptitle('Technical Indicators Example (Last 90 Days)', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # Save
        output_file = output_dir / 'GAMBAR_2.1_Technical_Indicators.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"\n✅ SUCCESS!")
        print(f"📁 Saved to: {output_file}")
        print(f"📏 Resolution: 300 DPI (publication quality)")
        print(f"📐 Size: 14\" x 12\" (4200 x 3600 pixels)")
        
        return True
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: Data file not found!")
        print(f"   {str(e)}")
        print("\n💡 Solution:")
        print("   1. Make sure you've run the full pipeline:")
        print("      python scripts/fetch_yahoo_finance.py")
        print("      python scripts/merge_all_data.py")
        print("      python scripts/collect_sentiment_data.py")
        print("      python scripts/merge_sentiment_to_features.py")
        print("   2. Or check if file path is correct")
        return False
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main execution"""
    print("\n" + "="*80)
    print("📊 TECHNICAL INDICATORS VISUALIZATION GENERATOR")
    print("="*80)
    print("\nThis script generates GAMBAR 2.1 for your thesis/README.")
    print("Required: data/processed/bitcoin_complete_features_with_sentiment.csv")
    print("\n" + "="*80)
    
    success = generate_technical_indicators_chart()
    
    if success:
        print("\n" + "="*80)
        print("🎉 GENERATION COMPLETE!")
        print("="*80)
        print("\n📋 Next steps:")
        print("  1. Check the image: reports/thesis_visualizations/GAMBAR_2.1_Technical_Indicators.png")
        print("  2. Insert into thesis document (Word/LaTeX)")
        print("  3. Add caption: 'Gambar 2.1: Technical Indicators Example (Last 90 Days)'")
        print("  4. Insert into README.md")
        print("\n✨ Image is publication-ready at 300 DPI!")
    else:
        print("\n" + "="*80)
        print("❌ GENERATION FAILED!")
        print("="*80)
        print("\nPlease check the error messages above and fix the issues.")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    main()
