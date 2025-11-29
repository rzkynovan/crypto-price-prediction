"""
BACKTESTING: Binary Classification Trading Strategy
===================================================
Simulates trading strategy using binary classification model:
- BUY signal: Model predicts UP
- SELL signal: Model predicts DOWN
- Hold position for 1 day, then re-evaluate

Calculates trading metrics:
- Total Return, Sharpe Ratio, Max Drawdown
- Win Rate, Profit Factor, Number of Trades

Author: AI Assistant for Novan
Date: 2025-11-29
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def calculate_metrics(returns, equity_curve):
    """Calculate trading performance metrics"""
    
    # Total return
    total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0] - 1) * 100
    
    # Annualized return
    days = len(equity_curve)
    years = days / 365
    annualized_return = ((equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1/years) - 1) * 100 if years > 0 else 0
    
    # Sharpe ratio (annualized)
    if len(returns) > 1 and returns.std() > 0:
        sharpe = np.sqrt(252) * (returns.mean() / returns.std())
    else:
        sharpe = 0
    
    # Max drawdown
    cummax = equity_curve.cummax()
    drawdown = (equity_curve - cummax) / cummax * 100
    max_drawdown = drawdown.min()
    
    # Win rate
    winning_trades = (returns > 0).sum()
    total_trades = len(returns[returns != 0])
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
    
    # Profit factor
    gross_profit = returns[returns > 0].sum()
    gross_loss = abs(returns[returns < 0].sum())
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.inf
    
    # Average win/loss
    avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
    avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0
    
    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'total_trades': total_trades,
        'winning_trades': int(winning_trades),
        'losing_trades': int(total_trades - winning_trades),
        'avg_win': avg_win,
        'avg_loss': avg_loss
    }

def backtest_strategy(df, model, scaler, le, feature_cols, initial_capital=10000, fee_rate=0.001):
    """
    Backtest binary classification strategy
    
    Args:
        df: DataFrame with test data
        model: Trained model
        scaler: Feature scaler
        le: Label encoder
        feature_cols: List of feature columns
        initial_capital: Starting capital
        fee_rate: Trading fee (0.001 = 0.1%)
    
    Returns:
        results: Dict with backtest results
    """
    
    print("Running backtest simulation...")
    
    # Prepare features
    X = df[feature_cols].values
    X_scaled = scaler.transform(X)
    
    # Get predictions and probabilities
    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)
    pred_labels = le.inverse_transform(predictions)
    
    # Initialize tracking
    capital = initial_capital
    position = 0  # 0 = no position, 1 = holding
    entry_price = 0
    
    equity_curve = [initial_capital]
    returns = [0]
    trades = []
    signals = []
    
    # Simulate trading
    for i in range(len(df)):
        current_price = df.iloc[i]['price']
        next_return = df.iloc[i]['target_return_1d'] if i < len(df) - 1 else 0
        
        signal = pred_labels[i]
        confidence = probabilities[i][1] if signal == 'UP' else probabilities[i][0]
        
        signals.append(signal)
        
        # Trading logic
        if position == 0:  # Not holding
            if signal == 'UP' and confidence > 0.5:  # Buy signal
                # Enter long position
                position = 1
                entry_price = current_price
                # Deduct fee
                capital *= (1 - fee_rate)
                
                trades.append({
                    'date': df.iloc[i]['date'],
                    'action': 'BUY',
                    'price': current_price,
                    'confidence': confidence,
                    'capital': capital
                })
        
        else:  # Holding position
            if signal == 'DOWN' or i == len(df) - 1:  # Sell signal or end
                # Exit position
                position = 0
                exit_price = current_price
                
                # Calculate return
                trade_return = (exit_price / entry_price - 1)
                capital *= (1 + trade_return)
                # Deduct fee
                capital *= (1 - fee_rate)
                
                returns.append(trade_return * 100)
                
                trades.append({
                    'date': df.iloc[i]['date'],
                    'action': 'SELL',
                    'price': current_price,
                    'entry_price': entry_price,
                    'return': trade_return * 100,
                    'capital': capital
                })
            else:
                # Hold position, track unrealized P&L
                unrealized_return = (current_price / entry_price - 1)
                returns.append(0)  # No realized return yet
        
        equity_curve.append(capital)
    
    # Convert to Series
    equity_curve = pd.Series(equity_curve)
    returns = pd.Series(returns)
    
    # Calculate metrics
    metrics = calculate_metrics(returns, equity_curve)
    
    # Add additional info
    metrics['initial_capital'] = initial_capital
    metrics['final_capital'] = capital
    metrics['fee_rate'] = fee_rate * 100
    
    return {
        'metrics': metrics,
        'equity_curve': equity_curve,
        'returns': returns,
        'trades': trades,
        'signals': signals,
        'dates': df['date'].values
    }

def main():
    print("="*80)
    print("BACKTESTING: BINARY CLASSIFICATION TRADING STRATEGY")
    print("="*80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Paths
    data_path = 'data/processed/bitcoin_advanced_features.csv'
    model_path = 'models/phase2b/xgboost_binary_classifier.json'
    scaler_path = 'models/phase2b/scaler_binary.pkl'
    le_path = 'models/phase2b/label_encoder_binary.pkl'
    report_dir = 'reports/phase3_backtest'
    os.makedirs(report_dir, exist_ok=True)
    
    # Load data
    print("STEP 1: LOADING DATA & MODELS")
    print("-"*80)
    
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    print(f"✓ Loaded {len(df)} records")
    
    # Load model
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    print(f"✓ Loaded model: {model_path}")
    
    # Load scaler and encoder
    import joblib
    scaler = joblib.load(scaler_path)
    le = joblib.load(le_path)
    print(f"✓ Loaded scaler & encoder")
    
    # Get features
    exclude_cols = ['date', 'target_return_1d', 'target_direction_1d', 'target_binary']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    print(f"✓ Features: {len(feature_cols)}")
    
    # Split data (same as training)
    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
    
    print(f"\nTest period: {test_df['date'].min()} to {test_df['date'].max()}")
    print(f"Test days: {len(test_df)}")
    
    # Backtest configuration
    print("\n" + "="*80)
    print("STEP 2: BACKTEST CONFIGURATION")
    print("-"*80)
    
    initial_capital = 10000
    fee_rate = 0.001  # 0.1%
    
    print(f"Initial Capital: ${initial_capital:,.2f}")
    print(f"Trading Fee: {fee_rate*100}% per trade")
    print(f"Strategy: BUY when predict UP, SELL when predict DOWN")
    print(f"Position: 100% capital per trade (all-in)")
    
    # Run backtest
    print("\n" + "="*80)
    print("STEP 3: RUNNING BACKTEST")
    print("-"*80)
    
    results = backtest_strategy(
        test_df, 
        model, 
        scaler, 
        le, 
        feature_cols,
        initial_capital=initial_capital,
        fee_rate=fee_rate
    )
    
    metrics = results['metrics']
    
    print("\n✓ Backtest completed!")
    print(f"\nTotal trades executed: {metrics['total_trades']}")
    print(f"Winning trades: {metrics['winning_trades']}")
    print(f"Losing trades: {metrics['losing_trades']}")
    
    # Display results
    print("\n" + "="*80)
    print("STEP 4: PERFORMANCE METRICS")
    print("-"*80)
    
    print(f"\n📊 RETURNS:")
    print(f"  Initial Capital:    ${metrics['initial_capital']:>12,.2f}")
    print(f"  Final Capital:      ${metrics['final_capital']:>12,.2f}")
    print(f"  Total Return:       {metrics['total_return']:>12.2f}%")
    print(f"  Annualized Return:  {metrics['annualized_return']:>12.2f}%")
    
    print(f"\n📈 RISK METRICS:")
    print(f"  Sharpe Ratio:       {metrics['sharpe_ratio']:>12.2f}")
    print(f"  Max Drawdown:       {metrics['max_drawdown']:>12.2f}%")
    
    print(f"\n🎯 TRADE METRICS:")
    print(f"  Total Trades:       {metrics['total_trades']:>12}")
    print(f"  Winning Trades:     {metrics['winning_trades']:>12}")
    print(f"  Losing Trades:      {metrics['losing_trades']:>12}")
    print(f"  Win Rate:           {metrics['win_rate']:>12.2f}%")
    print(f"  Profit Factor:      {metrics['profit_factor']:>12.2f}")
    print(f"  Avg Win:            {metrics['avg_win']:>12.2f}%")
    print(f"  Avg Loss:           {metrics['avg_loss']:>12.2f}%")
    
    # Benchmark: Buy & Hold
    print("\n" + "="*80)
    print("STEP 5: BENCHMARK (BUY & HOLD)")
    print("-"*80)
    
    buy_hold_return = (test_df.iloc[-1]['price'] / test_df.iloc[0]['price'] - 1) * 100
    buy_hold_drawdown = ((test_df['price'] - test_df['price'].cummax()) / test_df['price'].cummax() * 100).min()
    
    print(f"\nBuy & Hold Strategy:")
    print(f"  Total Return:       {buy_hold_return:>12.2f}%")
    print(f"  Max Drawdown:       {buy_hold_drawdown:>12.2f}%")
    
    print(f"\n{'✅' if metrics['total_return'] > buy_hold_return else '❌'} ML Strategy vs Buy & Hold:")
    print(f"  Excess Return:      {metrics['total_return'] - buy_hold_return:>12.2f}%")
    
    # Generate visualizations
    print("\n" + "="*80)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("-"*80)
    
    # 1. Equity Curve
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    
    # Equity curve
    equity_df = pd.DataFrame({
        'Date': results['dates'],
        'ML Strategy': results['equity_curve'][1:],
    })
    
    # Add Buy & Hold
    buy_hold_equity = initial_capital * (test_df['price'] / test_df.iloc[0]['price'])
    equity_df['Buy & Hold'] = buy_hold_equity.values
    
    axes[0].plot(equity_df['Date'], equity_df['ML Strategy'], label='ML Strategy', linewidth=2)
    axes[0].plot(equity_df['Date'], equity_df['Buy & Hold'], label='Buy & Hold', linewidth=2, alpha=0.7)
    axes[0].axhline(y=initial_capital, color='gray', linestyle='--', alpha=0.5, label='Initial Capital')
    axes[0].set_title('Equity Curve Comparison', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Capital ($)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Drawdown
    ml_cummax = equity_df['ML Strategy'].cummax()
    ml_drawdown = (equity_df['ML Strategy'] - ml_cummax) / ml_cummax * 100
    
    bh_cummax = equity_df['Buy & Hold'].cummax()
    bh_drawdown = (equity_df['Buy & Hold'] - bh_cummax) / bh_cummax * 100
    
    axes[1].fill_between(equity_df['Date'], ml_drawdown, 0, alpha=0.5, label='ML Strategy')
    axes[1].fill_between(equity_df['Date'], bh_drawdown, 0, alpha=0.5, label='Buy & Hold')
    axes[1].set_title('Drawdown Comparison', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Drawdown (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Trade signals
    buy_signals = [t for t in results['trades'] if t['action'] == 'BUY']
    sell_signals = [t for t in results['trades'] if t['action'] == 'SELL']
    
    axes[2].plot(test_df['date'], test_df['price'], label='BTC Price', color='black', linewidth=1.5)
    
    if buy_signals:
        buy_dates = [t['date'] for t in buy_signals]
        buy_prices = [t['price'] for t in buy_signals]
        axes[2].scatter(buy_dates, buy_prices, color='green', marker='^', s=100, label='BUY', zorder=5)
    
    if sell_signals:
        sell_dates = [t['date'] for t in sell_signals]
        sell_prices = [t['price'] for t in sell_signals]
        axes[2].scatter(sell_dates, sell_prices, color='red', marker='v', s=100, label='SELL', zorder=5)
    
    axes[2].set_title('Trading Signals', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Date')
    axes[2].set_ylabel('BTC Price ($)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    backtest_file = os.path.join(report_dir, 'backtest_results.png')
    plt.savefig(backtest_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {backtest_file}")
    plt.close()
    
    # 2. Returns distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    trade_returns = [t['return'] for t in results['trades'] if 'return' in t]
    
    if trade_returns:
        axes[0].hist(trade_returns, bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[0].set_title('Trade Returns Distribution', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Return (%)')
        axes[0].set_ylabel('Frequency')
        axes[0].grid(True, alpha=0.3)
        
        # Cumulative returns
        cumulative_returns = np.cumsum(trade_returns)
        axes[1].plot(cumulative_returns, linewidth=2)
        axes[1].axhline(y=0, color='red', linestyle='--', linewidth=1)
        axes[1].set_title('Cumulative Returns', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Trade Number')
        axes[1].set_ylabel('Cumulative Return (%)')
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    returns_file = os.path.join(report_dir, 'returns_analysis.png')
    plt.savefig(returns_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {returns_file}")
    plt.close()
    
    # Save detailed results
    print("\n" + "="*80)
    print("STEP 7: SAVING RESULTS")
    print("-"*80)
    
    # Save metadata
    metadata = {
        'date_created': datetime.now().isoformat(),
        'test_period': {
            'start': str(test_df['date'].min()),
            'end': str(test_df['date'].max()),
            'days': len(test_df)
        },
        'configuration': {
            'initial_capital': initial_capital,
            'fee_rate': fee_rate * 100,
            'strategy': 'Binary Classification (UP vs DOWN)'
        },
        'performance': metrics,
        'benchmark': {
            'buy_hold_return': float(buy_hold_return),
            'buy_hold_drawdown': float(buy_hold_drawdown),
            'excess_return': float(metrics['total_return'] - buy_hold_return)
        }
    }
    
    metadata_file = os.path.join(report_dir, 'backtest_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved: {metadata_file}")
    
    # Save trade log
    trades_df = pd.DataFrame(results['trades'])
    if not trades_df.empty:
        trades_file = os.path.join(report_dir, 'trade_log.csv')
        trades_df.to_csv(trades_file, index=False)
        print(f"✓ Trade log saved: {trades_file}")
    
    # Summary
    print("\n" + "="*80)
    print("BACKTESTING COMPLETED")
    print("="*80)
    
    print(f"\n💰 FINAL RESULTS:")
    print(f"  Strategy Return:    {metrics['total_return']:.2f}%")
    print(f"  Buy & Hold Return:  {buy_hold_return:.2f}%")
    print(f"  Excess Return:      {metrics['total_return'] - buy_hold_return:.2f}%")
    
    print(f"\n{'✅ OUTPERFORMED' if metrics['total_return'] > buy_hold_return else '❌ UNDERPERFORMED'} Buy & Hold")
    
    print(f"\n📊 KEY METRICS:")
    print(f"  Sharpe Ratio:       {metrics['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown:       {metrics['max_drawdown']:.2f}%")
    print(f"  Win Rate:           {metrics['win_rate']:.2f}%")
    print(f"  Profit Factor:      {metrics['profit_factor']:.2f}")
    
    print(f"\nReports saved to: {report_dir}")
    print("="*80)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == '__main__':
    main()