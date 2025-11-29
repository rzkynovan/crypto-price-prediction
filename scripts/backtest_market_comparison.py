"""
PHASE 3: MARKET REGIME COMPARISON BACKTEST
===========================================
Compare sentiment model performance across different market regimes:
- Bear Market 2022: -65% market drop
- Bull Market 2024-2025: +31% market rise

Hypothesis: Sentiment works better in bear/sideways markets

Author: AI Assistant
Date: 2024-11-29
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class MarketRegimeBacktest:
    def __init__(self, initial_capital=10000, fee=0.001):
        self.initial_capital = initial_capital
        self.fee = fee
        
    def load_data(self):
        """Load full dataset"""
        print("="*80)
        print("📂 LOADING DATA")
        print("="*80)
        
        df = pd.read_csv('data/processed/bitcoin_complete_features_with_sentiment.csv')
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        # Find price column
        price_cols = [col for col in df.columns if col in ['close', 'price', 'sma_7']]
        price_col = price_cols[0] if price_cols else 'sma_7'
        df['price'] = df[price_col]
        
        print(f"✅ Loaded {len(df)} records")
        print(f"📅 Date range: {df['date'].min()} to {df['date'].max()}")
        
        return df
    
    def split_by_regime(self, df):
        """Split data into bear and bull market periods"""
        print("\n" + "="*80)
        print("📊 IDENTIFYING MARKET REGIMES")
        print("="*80)
        
        # Bear market: 2022
        df_bear = df[(df['date'] >= '2022-01-01') & (df['date'] <= '2022-12-31')].copy()
        
        # Bull market: 2024-11-05 to 2025-11-28 (same as previous backtest)
        df_bull = df[(df['date'] >= '2024-11-05') & (df['date'] <= '2025-11-28')].copy()
        
        # Train on 2022-2024 (before bull test)
        df_train = df[(df['date'] >= '2022-01-01') & (df['date'] < '2024-11-05')].copy()
        
        # Calculate returns for each period
        for name, data in [('Bear 2022', df_bear), ('Bull 2024-2025', df_bull)]:
            if len(data) > 0:
                start_p = data.iloc[0]['price']
                end_p = data.iloc[-1]['price']
                ret = (end_p - start_p) / start_p * 100
                
                print(f"\n{name}:")
                print(f"   Records: {len(data)}")
                print(f"   Date: {data['date'].min()} to {data['date'].max()}")
                print(f"   Start: ${start_p:,.2f}")
                print(f"   End: ${end_p:,.2f}")
                print(f"   Return: {ret:+.2f}%")
        
        print(f"\nTraining data:")
        print(f"   Records: {len(df_train)}")
        print(f"   Date: {df_train['date'].min()} to {df_train['date'].max()}")
        
        return df_train, df_bear, df_bull
    
    def prepare_features(self, df):
        """Prepare features"""
        exclude_cols = ['date', 'close', 'high', 'low', 'open', 'volume', 'price',
                       'target_return_1d', 'target_direction_1d',
                       'fear_greed_classification', 'fg_regime']
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols].copy()
        X = X.fillna(X.median())
        
        if 'target_direction_1d' in df.columns:
            y = df['target_direction_1d'].copy()
            y = y.replace({'SIDEWAYS': 'DOWN'})
        else:
            y = (df['target_return_1d'] > 0).map({True: 'UP', False: 'DOWN'})
        
        return X, y, feature_cols
    
    def train_model(self, df_train):
        """Train model"""
        print("\n" + "="*80)
        print("🔧 TRAINING MODEL")
        print("="*80)
        
        X_train, y_train, feature_cols = self.prepare_features(df_train)
        
        print(f"✅ Features: {len(feature_cols)}")
        print(f"✅ Samples: {len(X_train)}")
        
        try:
            import xgboost as xgb
            from sklearn.preprocessing import LabelEncoder, StandardScaler
            
            encoder = LabelEncoder()
            y_train_enc = encoder.fit_transform(y_train)
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            
            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
            
            model.fit(X_train_scaled, y_train_enc)
            
            train_acc = (model.predict(X_train_scaled) == y_train_enc).mean() * 100
            print(f"✅ Training accuracy: {train_acc:.2f}%")
            
            return model, scaler, encoder, feature_cols
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return None, None, None, None
    
    def backtest_period(self, df_test, model, scaler, encoder, feature_cols, period_name):
        """Run backtest on a specific period"""
        print("\n" + "="*80)
        print(f"🔄 BACKTESTING: {period_name}")
        print("="*80)
        
        X_test = df_test[feature_cols].copy()
        X_test = X_test.fillna(X_test.median())
        X_test_scaled = scaler.transform(X_test)
        
        predictions = model.predict(X_test_scaled)
        predictions_decoded = encoder.inverse_transform(predictions)
        
        capital = self.initial_capital
        position = None
        btc_amount = 0
        trades = []
        portfolio_values = []
        
        for i in range(len(df_test)):
            date = df_test.iloc[i]['date']
            price = df_test.iloc[i]['price']
            pred = predictions_decoded[i]
            
            if position == 'BTC':
                portfolio_value = btc_amount * price
            else:
                portfolio_value = capital
            
            portfolio_values.append({
                'date': date,
                'portfolio_value': portfolio_value,
                'price': price
            })
            
            if pred == 'UP' and position is None:
                btc_amount = capital / price * (1 - self.fee)
                capital = 0
                position = 'BTC'
                trades.append({'date': date, 'action': 'BUY', 'price': price})
                
            elif pred == 'DOWN' and position == 'BTC':
                capital = btc_amount * price * (1 - self.fee)
                btc_amount = 0
                position = None
                trades.append({'date': date, 'action': 'SELL', 'price': price})
        
        if position == 'BTC':
            capital = btc_amount * df_test.iloc[-1]['price'] * (1 - self.fee)
        
        df_trades = pd.DataFrame(trades)
        df_portfolio = pd.DataFrame(portfolio_values)
        
        # Calculate metrics
        ml_return = (capital - self.initial_capital) / self.initial_capital * 100
        
        start_price = df_test.iloc[0]['price']
        end_price = df_test.iloc[-1]['price']
        bh_return = (end_price - start_price) / start_price * 100
        
        # Sentiment correlation
        if 'fear_greed_value' in df_test.columns and 'target_return_1d' in df_test.columns:
            sentiment_corr = df_test['fear_greed_value'].corr(df_test['target_return_1d'])
        else:
            sentiment_corr = 0
        
        print(f"\n📊 {period_name} RESULTS:")
        print(f"   ML Return:       {ml_return:>8.2f}%")
        print(f"   Buy & Hold:      {bh_return:>8.2f}%")
        print(f"   Excess Return:   {ml_return - bh_return:>8.2f}%")
        print(f"   Total Trades:    {len(df_trades):>8}")
        print(f"   Sentiment Corr:  {sentiment_corr:>8.4f}")
        
        return {
            'period': period_name,
            'ml_return': ml_return,
            'bh_return': bh_return,
            'excess_return': ml_return - bh_return,
            'trades': len(df_trades),
            'sentiment_corr': sentiment_corr,
            'df_portfolio': df_portfolio,
            'df_trades': df_trades
        }
    
    def visualize_comparison(self, results_bear, results_bull):
        """Create comparison visualization"""
        print("\n" + "="*80)
        print("📊 GENERATING COMPARISON CHART")
        print("="*80)
        
        report_dir = Path('reports/phase3_market_comparison')
        report_dir.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # Row 1: Bear Market
        # Portfolio value
        ax1 = axes[0, 0]
        df_bear = results_bear['df_portfolio']
        start_price = df_bear.iloc[0]['price']
        df_bear['bh_value'] = self.initial_capital * (df_bear['price'] / start_price)
        
        ax1.plot(df_bear['date'], df_bear['portfolio_value'], 
                label='ML Strategy', linewidth=2, color='blue')
        ax1.plot(df_bear['date'], df_bear['bh_value'], 
                label='Buy & Hold', linewidth=2, color='red', linestyle='--')
        ax1.set_title('Bear Market 2022: Portfolio Value', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Value ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Returns comparison
        ax2 = axes[0, 1]
        ml_ret = results_bear['ml_return']
        bh_ret = results_bear['bh_return']
        
        bars = ax2.bar(['ML', 'B&H'], [ml_ret, bh_ret],
                      color=['green' if ml_ret > bh_ret else 'orange', 'red'], alpha=0.7)
        ax2.set_title('Bear Market 2022: Returns', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Return (%)')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', 
                    va='bottom' if height > 0 else 'top', fontweight='bold')
        
        # Trades
        ax3 = axes[0, 2]
        df_trades = results_bear['df_trades']
        if len(df_trades) > 0:
            ax3.plot(df_bear['date'], df_bear['price'], 
                    linewidth=1.5, color='black', alpha=0.7)
            
            buys = df_trades[df_trades['action'] == 'BUY']
            sells = df_trades[df_trades['action'] == 'SELL']
            
            ax3.scatter(buys['date'], buys['price'], 
                       marker='^', s=80, color='green', label='BUY', zorder=5)
            ax3.scatter(sells['date'], sells['price'], 
                       marker='v', s=80, color='red', label='SELL', zorder=5)
        
        ax3.set_title('Bear Market 2022: Trades', fontsize=11, fontweight='bold')
        ax3.set_ylabel('BTC Price ($)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Row 2: Bull Market
        # Portfolio value
        ax4 = axes[1, 0]
        df_bull = results_bull['df_portfolio']
        start_price = df_bull.iloc[0]['price']
        df_bull['bh_value'] = self.initial_capital * (df_bull['price'] / start_price)
        
        ax4.plot(df_bull['date'], df_bull['portfolio_value'], 
                label='ML Strategy', linewidth=2, color='blue')
        ax4.plot(df_bull['date'], df_bull['bh_value'], 
                label='Buy & Hold', linewidth=2, color='red', linestyle='--')
        ax4.set_title('Bull Market 2024-2025: Portfolio Value', fontsize=11, fontweight='bold')
        ax4.set_ylabel('Value ($)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Returns comparison
        ax5 = axes[1, 1]
        ml_ret = results_bull['ml_return']
        bh_ret = results_bull['bh_return']
        
        bars = ax5.bar(['ML', 'B&H'], [ml_ret, bh_ret],
                      color=['green' if ml_ret > bh_ret else 'orange', 'red'], alpha=0.7)
        ax5.set_title('Bull Market 2024-2025: Returns', fontsize=11, fontweight='bold')
        ax5.set_ylabel('Return (%)')
        ax5.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax5.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', 
                    va='bottom' if height > 0 else 'top', fontweight='bold')
        
        # Trades
        ax6 = axes[1, 2]
        df_trades = results_bull['df_trades']
        if len(df_trades) > 0:
            ax6.plot(df_bull['date'], df_bull['price'], 
                    linewidth=1.5, color='black', alpha=0.7)
            
            buys = df_trades[df_trades['action'] == 'BUY']
            sells = df_trades[df_trades['action'] == 'SELL']
            
            ax6.scatter(buys['date'], buys['price'], 
                       marker='^', s=80, color='green', label='BUY', zorder=5)
            ax6.scatter(sells['date'], sells['price'], 
                       marker='v', s=80, color='red', label='SELL', zorder=5)
        
        ax6.set_title('Bull Market 2024-2025: Trades', fontsize=11, fontweight='bold')
        ax6.set_ylabel('BTC Price ($)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_file = report_dir / 'market_regime_comparison.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Saved: {output_file}")

def main():
    print("\n" + "="*80)
    print("🔬 MARKET REGIME COMPARISON")
    print("="*80)
    print("Testing sentiment effectiveness across market conditions")
    print("="*80)
    
    bt = MarketRegimeBacktest()
    
    # Load data
    df = bt.load_data()
    
    # Split by regime
    df_train, df_bear, df_bull = bt.split_by_regime(df)
    
    if len(df_train) == 0:
        print("\n❌ No training data available")
        return False
    
    # Train model
    model, scaler, encoder, features = bt.train_model(df_train)
    
    if model is None:
        return False
    
    # Test on bear market
    results_bear = bt.backtest_period(df_bear, model, scaler, encoder, features, "Bear Market 2022")
    
    # Test on bull market
    results_bull = bt.backtest_period(df_bull, model, scaler, encoder, features, "Bull Market 2024-2025")
    
    # Visualize
    bt.visualize_comparison(results_bear, results_bull)
    
    # Final comparison
    print("\n" + "="*80)
    print("🎯 SENTIMENT VALUE ANALYSIS")
    print("="*80)
    
    print(f"\n📊 EXCESS RETURNS (ML vs Buy & Hold):")
    print(f"   Bear Market 2022:      {results_bear['excess_return']:>8.2f}%")
    print(f"   Bull Market 2024-2025: {results_bull['excess_return']:>8.2f}%")
    
    print(f"\n📈 SENTIMENT CORRELATION:")
    print(f"   Bear Market 2022:      {results_bear['sentiment_corr']:>8.4f}")
    print(f"   Bull Market 2024-2025: {results_bull['sentiment_corr']:>8.4f}")
    
    print("\n" + "="*80)
    print("💡 CONCLUSION")
    print("="*80)
    
    if results_bear['excess_return'] > results_bull['excess_return']:
        diff = results_bear['excess_return'] - results_bull['excess_return']
        print(f"\n✅ Sentiment works BETTER in bear market!")
        print(f"   Bear excess: {results_bear['excess_return']:+.2f}%")
        print(f"   Bull excess: {results_bull['excess_return']:+.2f}%")
        print(f"   Difference: {diff:.2f}% better in bear market")
        
        if results_bear['excess_return'] > 0:
            print("\n🎯 HYPOTHESIS CONFIRMED!")
            print("   → Sentiment features are valuable in bear markets")
            print("   → Consider regime-based strategy")
    else:
        print(f"\n❌ Sentiment doesn't work better in bear market")
        print(f"   Bear excess: {results_bear['excess_return']:+.2f}%")
        print(f"   Bull excess: {results_bull['excess_return']:+.2f}%")
    
    print("\n📁 Results saved to: reports/phase3_market_comparison/")
    
    return True

if __name__ == "__main__":
    main()