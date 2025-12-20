"""
GENERATE MISSING BACKTEST VISUALIZATIONS
=========================================
Creates 2 missing visualizations for BAB 4:
1. backtest_monthly_returns.png - Monthly returns heatmap
2. backtest_trades_distribution.png - Win/loss distribution

Author: AI Assistant for Novan
Date: 2025-12-04
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_backtest_results():
    """Load backtest results from saved files"""
    
    print("Loading backtest results...")
    
    # Paths
    report_dir = 'reports/phase3_backtest'
    metadata_path = os.path.join(report_dir, 'backtest_metadata.json')
    trade_log_path = os.path.join(report_dir, 'trade_log.csv')
    
    # Check if files exist
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    if not os.path.exists(trade_log_path):
        raise FileNotFoundError(f"Trade log not found: {trade_log_path}")
    
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Load trade log
    trades_df = pd.read_csv(trade_log_path)
    trades_df['date'] = pd.to_datetime(trades_df['date'])
    
    print(f"✓ Loaded {len(trades_df)} trades")
    print(f"✓ Period: {trades_df['date'].min()} to {trades_df['date'].max()}")
    
    return metadata, trades_df

def generate_monthly_returns_heatmap(trades_df, report_dir):
    """
    Generate monthly returns heatmap
    Shows returns aggregated by year and month
    """
    
    print("\n" + "="*80)
    print("GENERATING: Monthly Returns Heatmap")
    print("="*80)
    
    # Filter only SELL trades (realized returns)
    sell_trades = trades_df[trades_df['action'] == 'SELL'].copy()
    
    if sell_trades.empty:
        print("❌ No SELL trades found, skipping monthly returns visualization")
        return
    
    # Extract year and month
    sell_trades['year'] = sell_trades['date'].dt.year
    sell_trades['month'] = sell_trades['date'].dt.month
    sell_trades['month_name'] = sell_trades['date'].dt.strftime('%b')
    
    # Aggregate returns by year-month
    monthly_returns = sell_trades.groupby(['year', 'month', 'month_name'])['return'].sum().reset_index()
    
    print(f"✓ Aggregated {len(monthly_returns)} month periods")
    print(f"  Year range: {monthly_returns['year'].min()} - {monthly_returns['year'].max()}")
    
    # Pivot for heatmap
    pivot_data = monthly_returns.pivot(index='month_name', columns='year', values='return')
    
    # Reorder months (Jan to Dec)
    month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    pivot_data = pivot_data.reindex([m for m in month_order if m in pivot_data.index])
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Generate heatmap
    sns.heatmap(
        pivot_data, 
        annot=True, 
        fmt='.2f', 
        cmap='RdYlGn',
        center=0,
        cbar_kws={'label': 'Return (%)'},
        linewidths=0.5,
        linecolor='gray',
        ax=ax
    )
    
    ax.set_title('Monthly Returns Heatmap (ML Strategy)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Month', fontsize=12, fontweight='bold')
    
    # Add statistics text
    total_return = monthly_returns['return'].sum()
    avg_monthly = monthly_returns['return'].mean()
    best_month = monthly_returns.loc[monthly_returns['return'].idxmax()]
    worst_month = monthly_returns.loc[monthly_returns['return'].idxmin()]
    
    stats_text = f"Total Return: {total_return:.2f}%\n"
    stats_text += f"Avg Monthly: {avg_monthly:.2f}%\n"
    stats_text += f"Best: {best_month['month_name']} {int(best_month['year'])} ({best_month['return']:.2f}%)\n"
    stats_text += f"Worst: {worst_month['month_name']} {int(worst_month['year'])} ({worst_month['return']:.2f}%)"
    
    ax.text(1.15, 0.5, stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save
    output_path = os.path.join(report_dir, 'backtest_monthly_returns.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()
    
    # Print summary
    print(f"\n📊 MONTHLY RETURNS SUMMARY:")
    print(f"  Total Months Traded:  {len(monthly_returns)}")
    print(f"  Total Return:         {total_return:.2f}%")
    print(f"  Avg Monthly Return:   {avg_monthly:.2f}%")
    print(f"  Best Month:           {best_month['month_name']} {int(best_month['year'])} ({best_month['return']:.2f}%)")
    print(f"  Worst Month:          {worst_month['month_name']} {int(worst_month['year'])} ({worst_month['return']:.2f}%)")
    print(f"  Positive Months:      {(monthly_returns['return'] > 0).sum()} ({(monthly_returns['return'] > 0).sum()/len(monthly_returns)*100:.1f}%)")

def generate_trades_distribution(trades_df, metadata, report_dir):
    """
    Generate trades distribution visualization
    Shows win/loss distribution, trade sizes, and performance metrics
    """
    
    print("\n" + "="*80)
    print("GENERATING: Trades Distribution")
    print("="*80)
    
    # Filter only SELL trades (completed trades)
    sell_trades = trades_df[trades_df['action'] == 'SELL'].copy()
    
    if sell_trades.empty:
        print("❌ No SELL trades found, skipping trades distribution visualization")
        return
    
    # Categorize trades
    sell_trades['category'] = sell_trades['return'].apply(
        lambda x: 'Win' if x > 0 else ('Loss' if x < 0 else 'Neutral')
    )
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # 1. Win/Loss Distribution (Pie Chart)
    ax1 = fig.add_subplot(gs[0, 0])
    
    category_counts = sell_trades['category'].value_counts()
    colors = {'Win': '#4CAF50', 'Loss': '#F44336', 'Neutral': '#9E9E9E'}
    pie_colors = [colors[cat] for cat in category_counts.index]
    
    wedges, texts, autotexts = ax1.pie(
        category_counts.values,
        labels=category_counts.index,
        autopct='%1.1f%%',
        colors=pie_colors,
        startangle=90,
        textprops={'fontsize': 12, 'fontweight': 'bold'}
    )
    
    ax1.set_title('Win/Loss Distribution', fontsize=14, fontweight='bold')
    
    # 2. Returns Distribution (Histogram)
    ax2 = fig.add_subplot(gs[0, 1])
    
    wins = sell_trades[sell_trades['return'] > 0]['return']
    losses = sell_trades[sell_trades['return'] < 0]['return']
    
    ax2.hist(wins, bins=15, alpha=0.7, color='#4CAF50', label='Winning Trades', edgecolor='black')
    ax2.hist(losses, bins=15, alpha=0.7, color='#F44336', label='Losing Trades', edgecolor='black')
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=2)
    
    ax2.set_title('Returns Distribution', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Return (%)', fontsize=11)
    ax2.set_ylabel('Frequency', fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Trade Size Analysis
    ax3 = fig.add_subplot(gs[1, :])
    
    # Scatter plot: Trade number vs Return
    win_mask = sell_trades['return'] > 0
    loss_mask = sell_trades['return'] < 0
    
    trade_numbers = range(1, len(sell_trades) + 1)
    
    ax3.scatter(
        [i for i, m in zip(trade_numbers, win_mask) if m],
        sell_trades[win_mask]['return'].values,
        color='#4CAF50',
        s=100,
        alpha=0.7,
        label='Winning Trades',
        edgecolor='black'
    )
    
    ax3.scatter(
        [i for i, m in zip(trade_numbers, loss_mask) if m],
        sell_trades[loss_mask]['return'].values,
        color='#F44336',
        s=100,
        alpha=0.7,
        label='Losing Trades',
        edgecolor='black'
    )
    
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1.5)
    
    # Add cumulative return line
    cumulative_returns = sell_trades['return'].cumsum()
    ax3_twin = ax3.twinx()
    ax3_twin.plot(trade_numbers, cumulative_returns.values, 
                  color='#2196F3', linewidth=2.5, label='Cumulative Return', alpha=0.8)
    ax3_twin.set_ylabel('Cumulative Return (%)', fontsize=11, color='#2196F3')
    ax3_twin.tick_params(axis='y', labelcolor='#2196F3')
    
    ax3.set_title('Trade Performance Over Time', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Trade Number', fontsize=11)
    ax3.set_ylabel('Trade Return (%)', fontsize=11)
    ax3.legend(loc='upper left', fontsize=10)
    ax3_twin.legend(loc='upper right', fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # 4. Performance Metrics Table
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.axis('off')
    
    # Calculate metrics
    win_rate = metadata['performance']['win_rate']
    total_trades = metadata['performance']['total_trades']
    winning_trades = metadata['performance']['winning_trades']
    losing_trades = metadata['performance']['losing_trades']
    avg_win = metadata['performance']['avg_win']
    avg_loss = metadata['performance']['avg_loss']
    profit_factor = metadata['performance']['profit_factor']
    
    metrics_data = [
        ['Metric', 'Value'],
        ['Total Trades', f"{total_trades}"],
        ['Winning Trades', f"{winning_trades} ({win_rate:.1f}%)"],
        ['Losing Trades', f"{losing_trades} ({100-win_rate:.1f}%)"],
        ['Avg Win', f"{avg_win:.2f}%"],
        ['Avg Loss', f"{avg_loss:.2f}%"],
        ['Profit Factor', f"{profit_factor:.2f}"],
        ['Risk/Reward Ratio', f"{abs(avg_win/avg_loss):.2f}" if avg_loss != 0 else "N/A"]
    ]
    
    table = ax4.table(
        cellText=metrics_data,
        cellLoc='left',
        loc='center',
        colWidths=[0.5, 0.5]
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#2196F3')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(metrics_data)):
        color = '#E3F2FD' if i % 2 == 0 else 'white'
        for j in range(2):
            table[(i, j)].set_facecolor(color)
    
    ax4.set_title('Performance Metrics', fontsize=14, fontweight='bold', pad=20)
    
    # 5. Best/Worst Trades
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis('off')
    
    # Get top 5 best and worst trades
    best_trades = sell_trades.nlargest(5, 'return')[['date', 'return']].copy()
    worst_trades = sell_trades.nsmallest(5, 'return')[['date', 'return']].copy()
    
    best_trades['date'] = best_trades['date'].dt.strftime('%Y-%m-%d')
    worst_trades['date'] = worst_trades['date'].dt.strftime('%Y-%m-%d')
    
    # Create table data
    extreme_data = [['Top 5 Best Trades', 'Return'], ['', '']]
    for _, row in best_trades.iterrows():
        extreme_data.append([row['date'], f"{row['return']:.2f}%"])
    
    extreme_data.append(['', ''])
    extreme_data.append(['Top 5 Worst Trades', 'Return'])
    extreme_data.append(['', ''])
    
    for _, row in worst_trades.iterrows():
        extreme_data.append([row['date'], f"{row['return']:.2f}%"])
    
    table2 = ax5.table(
        cellText=extreme_data,
        cellLoc='left',
        loc='center',
        colWidths=[0.6, 0.4]
    )
    
    table2.auto_set_font_size(False)
    table2.set_fontsize(9)
    table2.scale(1, 1.5)
    
    # Style headers
    table2[(0, 0)].set_facecolor('#4CAF50')
    table2[(0, 0)].set_text_props(weight='bold', color='white')
    table2[(0, 1)].set_facecolor('#4CAF50')
    table2[(0, 1)].set_text_props(weight='bold', color='white')
    
    table2[(7, 0)].set_facecolor('#F44336')
    table2[(7, 0)].set_text_props(weight='bold', color='white')
    table2[(7, 1)].set_facecolor('#F44336')
    table2[(7, 1)].set_text_props(weight='bold', color='white')
    
    ax5.set_title('Extreme Trades', fontsize=14, fontweight='bold', pad=20)
    
    # Overall title
    fig.suptitle('Trading Strategy - Comprehensive Trades Analysis', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    
    # Save
    output_path = os.path.join(report_dir, 'backtest_trades_distribution.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()
    
    # Print summary
    print(f"\n📊 TRADES DISTRIBUTION SUMMARY:")
    print(f"  Total Trades:         {total_trades}")
    print(f"  Winning Trades:       {winning_trades} ({win_rate:.1f}%)")
    print(f"  Losing Trades:        {losing_trades} ({100-win_rate:.1f}%)")
    print(f"  Avg Win:              {avg_win:.2f}%")
    print(f"  Avg Loss:             {avg_loss:.2f}%")
    print(f"  Profit Factor:        {profit_factor:.2f}")
    print(f"  Best Trade:           {best_trades.iloc[0]['date']} ({best_trades.iloc[0]['return']:.2f}%)")
    print(f"  Worst Trade:          {worst_trades.iloc[0]['date']} ({worst_trades.iloc[0]['return']:.2f}%)")

def main():
    print("="*80)
    print("GENERATE MISSING BACKTEST VISUALIZATIONS")
    print("="*80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Output directory
    report_dir = 'reports/phase3_backtest'
    
    try:
        # Load data
        print("STEP 1: LOAD BACKTEST RESULTS")
        print("-"*80)
        metadata, trades_df = load_backtest_results()
        
        # Generate visualizations
        print("\nSTEP 2: GENERATE VISUALIZATIONS")
        print("-"*80)
        
        # 1. Monthly returns heatmap
        generate_monthly_returns_heatmap(trades_df, report_dir)
        
        # 2. Trades distribution
        generate_trades_distribution(trades_df, metadata, report_dir)
        
        # Summary
        print("\n" + "="*80)
        print("GENERATION COMPLETED")
        print("="*80)
        
        print(f"\n✅ Successfully generated 2 visualizations:")
        print(f"  1. backtest_monthly_returns.png")
        print(f"  2. backtest_trades_distribution.png")
        
        print(f"\n📂 Output directory: {report_dir}")
        
        print(f"\n💡 USAGE IN THESIS (BAB 4.2):")
        print(f"  [INSERT: reports/phase3_backtest/backtest_monthly_returns.png]")
        print(f"  GAMBAR 4.X: Heatmap Returns Bulanan Strategi ML")
        print(f"")
        print(f"  [INSERT: reports/phase3_backtest/backtest_trades_distribution.png]")
        print(f"  GAMBAR 4.Y: Analisis Distribusi Trading")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print(f"\n💡 SOLUTION: Run backtest first using:")
        print(f"  python scripts/backtest_binary_strategy.py")
        return
    
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*80)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == '__main__':
    main()