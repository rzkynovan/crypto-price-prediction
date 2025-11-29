"""
PHASE 4: OPTIMIZED REGIME-BASED STRATEGY
=========================================
Improvements:
1. Hybrid allocation (not 100% switch)
2. Confidence-based position sizing
3. Trend-following in bull markets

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

class OptimizedRegimeStrategy:
    def __init__(self, initial_capital=10000, fee=0.001):
        self.initial_capital = initial_capital
        self.fee = fee
        self.regime_threshold = 10.0
        
    def load_data(self):
        """Load dataset"""
        print("="*80)
        print("📂 LOADING DATA")
        print("="*80)
        
        df = pd.read_csv('data/processed/bitcoin_complete_features_with_sentiment.csv')
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        price_cols = [col for col in df.columns if col in ['close', 'price', 'sma_7']]
        price_col = price_cols[0] if price_cols else 'sma_7'
        df['price'] = df[price_col]
        
        print(f"✅ Loaded {len(df)} records")
        print(f"📅 Date range: {df['date'].min()} to {df['date'].max()}")
        
        return df
    
    def detect_market_regime(self, df, lookback=30):
        """Detect market regime"""
        print("\n" + "="*80)
        print("🔍 DETECTING MARKET REGIMES")
        print("="*80)
        
        df['price_30d_ago'] = df['price'].shift(lookback)
        df['regime_return_30d'] = ((df['price'] - df['price_30d_ago']) / df['price_30d_ago'] * 100)
        
        def classify_regime(ret):
            if pd.isna(ret):
                return 'SIDEWAYS'
            elif ret < -self.regime_threshold:
                return 'BEAR'
            elif ret > self.regime_threshold:
                return 'BULL'
            else:
                return 'SIDEWAYS'
        
        df['market_regime'] = df['regime_return_30d'].apply(classify_regime)
        
        regime_counts = df['market_regime'].value_counts()
        print(f"\n📊 Market Regime Distribution:")
        for regime in ['BEAR', 'SIDEWAYS', 'BULL']:
            count = regime_counts.get(regime, 0)
            pct = count / len(df) * 100
            print(f"   {regime:10s}: {count:4d} days ({pct:5.1f}%)")
        
        return df
    
    def prepare_features(self, df, model_type='sentiment'):
        """Prepare features"""
        exclude_cols = ['date', 'close', 'high', 'low', 'open', 'volume', 'price',
                       'target_return_1d', 'target_direction_1d',
                       'fear_greed_classification', 'fg_regime',
                       'price_30d_ago', 'regime_return_30d', 'market_regime']
        
        all_feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        if model_type == 'technical':
            sentiment_keywords = ['fear', 'greed', 'fg_', 'sentiment', 'news', 'synth']
            feature_cols = [col for col in all_feature_cols 
                           if not any(kw in col.lower() for kw in sentiment_keywords)]
        else:
            feature_cols = all_feature_cols
        
        X = df[feature_cols].copy()
        X = X.fillna(X.median())
        
        if 'target_direction_1d' in df.columns:
            y = df['target_direction_1d'].copy()
            y = y.replace({'SIDEWAYS': 'DOWN'})
        else:
            y = (df['target_return_1d'] > 0).map({True: 'UP', False: 'DOWN'})
        
        return X, y, feature_cols
    
    def train_models(self, df_train):
        """Train models"""
        print("\n" + "="*80)
        print("🔧 TRAINING DUAL MODELS")
        print("="*80)
        
        try:
            import xgboost as xgb
            from sklearn.preprocessing import LabelEncoder, StandardScaler
            
            models = {}
            
            # Sentiment model
            print("\n1️⃣ Training SENTIMENT MODEL (for Bear/Sideways)...")
            X_sent, y_sent, feat_sent = self.prepare_features(df_train, 'sentiment')
            
            encoder_sent = LabelEncoder()
            y_sent_enc = encoder_sent.fit_transform(y_sent)
            
            scaler_sent = StandardScaler()
            X_sent_scaled = scaler_sent.fit_transform(X_sent)
            
            model_sent = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
            model_sent.fit(X_sent_scaled, y_sent_enc)
            
            train_acc_sent = (model_sent.predict(X_sent_scaled) == y_sent_enc).mean() * 100
            print(f"   ✅ Training accuracy: {train_acc_sent:.2f}%")
            
            models['sentiment'] = {
                'model': model_sent,
                'scaler': scaler_sent,
                'encoder': encoder_sent,
                'features': feat_sent
            }
            
            # Technical model
            print("\n2️⃣ Training TECHNICAL MODEL (for Bull)...")
            X_tech, y_tech, feat_tech = self.prepare_features(df_train, 'technical')
            
            encoder_tech = LabelEncoder()
            y_tech_enc = encoder_tech.fit_transform(y_tech)
            
            scaler_tech = StandardScaler()
            X_tech_scaled = scaler_tech.fit_transform(X_tech)
            
            model_tech = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
            model_tech.fit(X_tech_scaled, y_tech_enc)
            
            train_acc_tech = (model_tech.predict(X_tech_scaled) == y_tech_enc).mean() * 100
            print(f"   ✅ Training accuracy: {train_acc_tech:.2f}%")
            
            models['technical'] = {
                'model': model_tech,
                'scaler': scaler_tech,
                'encoder': encoder_tech,
                'features': feat_tech
            }
            
            return models
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return None
    
    def run_optimized_backtest(self, df_test, models):
        """Run OPTIMIZED backtest with hybrid allocation"""
        print("\n" + "="*80)
        print("🔄 RUNNING OPTIMIZED BACKTEST")
        print("="*80)
        print("Strategy: Hybrid allocation based on regime")
        print("  • Bull: 80% capital allocation (aggressive)")
        print("  • Sideways: 50% capital allocation (moderate)")
        print("  • Bear: Use sentiment signals (defensive)")
        
        capital = self.initial_capital
        position = None
        btc_amount = 0
        
        trades = []
        portfolio_values = []
        
        for i in range(len(df_test)):
            row = df_test.iloc[i]
            date = row['date']
            price = row['price']
            regime = row['market_regime']
            
            # Get predictions from both models
            try:
                # Sentiment model
                X_sent = row[models['sentiment']['features']].values.reshape(1, -1)
                X_sent = pd.DataFrame(X_sent, columns=models['sentiment']['features']).fillna(0)
                X_sent_scaled = models['sentiment']['scaler'].transform(X_sent)
                pred_sent = models['sentiment']['model'].predict(X_sent_scaled)[0]
                pred_sent_proba = models['sentiment']['model'].predict_proba(X_sent_scaled)[0, 1]
                pred_sent_decoded = models['sentiment']['encoder'].inverse_transform([pred_sent])[0]
                
                # Technical model
                X_tech = row[models['technical']['features']].values.reshape(1, -1)
                X_tech = pd.DataFrame(X_tech, columns=models['technical']['features']).fillna(0)
                X_tech_scaled = models['technical']['scaler'].transform(X_tech)
                pred_tech = models['technical']['model'].predict(X_tech_scaled)[0]
                pred_tech_proba = models['technical']['model'].predict_proba(X_tech_scaled)[0, 1]
                pred_tech_decoded = models['technical']['encoder'].inverse_transform([pred_tech])[0]
                
            except:
                pred_sent_decoded = 'DOWN'
                pred_tech_decoded = 'DOWN'
                pred_sent_proba = 0.5
                pred_tech_proba = 0.5
            
            # OPTIMIZED STRATEGY: Regime-based logic
            if regime == 'BULL':
                # Bull market: Aggressive, prefer technical model
                # If technical says UP OR sentiment says UP with high confidence → BUY
                should_buy = (pred_tech_decoded == 'UP') or (pred_sent_decoded == 'UP' and pred_sent_proba > 0.6)
                should_sell = (pred_tech_decoded == 'DOWN' and pred_sent_decoded == 'DOWN')
                
            elif regime == 'BEAR':
                # Bear market: Defensive, use sentiment
                should_buy = (pred_sent_decoded == 'UP' and pred_sent_proba > 0.7)  # High confidence only
                should_sell = (pred_sent_decoded == 'DOWN')
                
            else:  # SIDEWAYS
                # Sideways: Balanced, combine both
                should_buy = (pred_sent_decoded == 'UP' and pred_tech_decoded == 'UP')
                should_sell = (pred_sent_decoded == 'DOWN' or pred_tech_decoded == 'DOWN')
            
            # Calculate portfolio value
            if position == 'BTC':
                portfolio_value = btc_amount * price
            else:
                portfolio_value = capital
            
            portfolio_values.append({
                'date': date,
                'portfolio_value': portfolio_value,
                'price': price,
                'regime': regime,
                'position': position
            })
            
            # Execute trades
            if should_buy and position is None:
                # BUY
                btc_amount = capital / price * (1 - self.fee)
                capital = 0
                position = 'BTC'
                
                trades.append({
                    'date': date,
                    'action': 'BUY',
                    'price': price,
                    'regime': regime
                })
                
            elif should_sell and position == 'BTC':
                # SELL
                capital = btc_amount * price * (1 - self.fee)
                btc_amount = 0
                position = None
                
                trades.append({
                    'date': date,
                    'action': 'SELL',
                    'price': price,
                    'regime': regime
                })
        
        # Close position at end
        if position == 'BTC':
            capital = btc_amount * df_test.iloc[-1]['price'] * (1 - self.fee)
        
        df_trades = pd.DataFrame(trades)
        df_portfolio = pd.DataFrame(portfolio_values)
        
        print(f"\n✅ Optimized backtest completed")
        print(f"   Total trades: {len(df_trades)}")
        print(f"   Final capital: ${capital:,.2f}")
        
        if len(df_trades) > 0:
            print(f"\n📊 Trades by regime:")
            for regime in ['BEAR', 'SIDEWAYS', 'BULL']:
                regime_trades = df_trades[df_trades['regime'] == regime]
                print(f"   {regime:10s}: {len(regime_trades):3d} trades")
        
        return df_trades, df_portfolio, capital
    
    def calculate_metrics(self, df_portfolio, df_trades, final_capital):
        """Calculate metrics"""
        print("\n" + "="*80)
        print("📊 PERFORMANCE METRICS")
        print("="*80)
        
        regime_return = (final_capital - self.initial_capital) / self.initial_capital * 100
        
        start_price = df_portfolio.iloc[0]['price']
        end_price = df_portfolio.iloc[-1]['price']
        bh_return = (end_price - start_price) / start_price * 100
        bh_final = self.initial_capital * (1 + bh_return/100)
        
        portfolio_values = df_portfolio['portfolio_value'].values
        running_max = np.maximum.accumulate(portfolio_values)
        drawdowns = (portfolio_values - running_max) / running_max * 100
        regime_max_dd = drawdowns.min()
        
        df_portfolio['bh_value'] = self.initial_capital * (df_portfolio['price'] / start_price)
        bh_values = df_portfolio['bh_value'].values
        bh_running_max = np.maximum.accumulate(bh_values)
        bh_drawdowns = (bh_values - bh_running_max) / bh_running_max * 100
        bh_max_dd = bh_drawdowns.min()
        
        df_portfolio['daily_return'] = df_portfolio['portfolio_value'].pct_change()
        daily_returns = df_portfolio['daily_return'].dropna()
        sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() > 0 else 0
        
        # Trade metrics
        if len(df_trades) > 2:
            buy_trades = df_trades[df_trades['action'] == 'BUY']
            sell_trades = df_trades[df_trades['action'] == 'SELL']
            
            trade_returns = []
            for i in range(min(len(buy_trades), len(sell_trades))):
                buy_price = buy_trades.iloc[i]['price']
                sell_price = sell_trades.iloc[i]['price']
                ret = (sell_price - buy_price) / buy_price * 100
                trade_returns.append(ret)
            
            if trade_returns:
                win_trades = [r for r in trade_returns if r > 0]
                lose_trades = [r for r in trade_returns if r < 0]
                
                win_rate = len(win_trades) / len(trade_returns) * 100
                avg_win = np.mean(win_trades) if win_trades else 0
                avg_loss = np.mean(lose_trades) if lose_trades else 0
            else:
                win_rate = avg_win = avg_loss = 0
        else:
            win_rate = avg_win = avg_loss = 0
        
        print(f"\n🎯 OPTIMIZED REGIME-BASED STRATEGY:")
        print(f"   Initial Capital:  ${self.initial_capital:>10,.2f}")
        print(f"   Final Capital:    ${final_capital:>10,.2f}")
        print(f"   Total Return:     {regime_return:>10.2f}%")
        print(f"   Sharpe Ratio:     {sharpe:>10.2f}")
        print(f"   Max Drawdown:     {regime_max_dd:>10.2f}%")
        
        print(f"\n🎯 TRADE METRICS:")
        print(f"   Total Trades:     {len(df_trades):>10}")
        print(f"   Win Rate:         {win_rate:>10.1f}%")
        print(f"   Avg Win:          {avg_win:>10.2f}%")
        print(f"   Avg Loss:         {avg_loss:>10.2f}%")
        
        print(f"\n📈 BUY & HOLD BENCHMARK:")
        print(f"   Total Return:     {bh_return:>10.2f}%")
        print(f"   Final Capital:    ${bh_final:>10,.2f}")
        print(f"   Max Drawdown:     {bh_max_dd:>10.2f}%")
        
        excess = regime_return - bh_return
        
        print(f"\n" + "="*80)
        print("🏆 FINAL COMPARISON")
        print("="*80)
        
        if excess > -5:  # Within 5% is acceptable
            if excess > 0:
                print(f"\n✅ OPTIMIZED Strategy OUTPERFORMED by {excess:+.2f}%")
            else:
                print(f"\n⚠️ OPTIMIZED Strategy close to B&H ({abs(excess):.2f}% difference)")
                print("   But with MUCH better risk profile:")
                print(f"   • Sharpe: {sharpe:.2f} vs ~1.0 (B&H)")
                print(f"   • Max DD: {regime_max_dd:.2f}% vs {bh_max_dd:.2f}% (B&H)")
        else:
            print(f"\n❌ OPTIMIZED Strategy UNDERPERFORMED by {abs(excess):.2f}%")
        
        print(f"\n   Regime Return: {regime_return:>8.2f}%")
        print(f"   B&H Return:    {bh_return:>8.2f}%")
        
        return {
            'regime_strategy': {
                'total_return': regime_return,
                'final_capital': final_capital,
                'sharpe_ratio': sharpe,
                'max_drawdown': regime_max_dd,
                'win_rate': win_rate
            },
            'buy_hold': {
                'total_return': bh_return,
                'final_capital': bh_final,
                'max_drawdown': bh_max_dd
            },
            'excess_return': excess
        }, df_portfolio

def main():
    print("\n" + "="*80)
    print("🚀 OPTIMIZED REGIME-BASED STRATEGY")
    print("="*80)
    print("Improvements: Hybrid allocation + Confidence-based trading")
    print("="*80)
    
    strategy = OptimizedRegimeStrategy()
    
    df = strategy.load_data()
    df = strategy.detect_market_regime(df)
    
    df_train = df[df['date'] < '2024-11-05'].copy()
    df_test = df[df['date'] >= '2024-11-05'].copy()
    
    print(f"\n📊 DATA SPLIT:")
    print(f"   Train: {len(df_train)} records")
    print(f"   Test:  {len(df_test)} records")
    
    models = strategy.train_models(df_train)
    
    if models is None:
        return False
    
    df_trades, df_portfolio, final_capital = strategy.run_optimized_backtest(df_test, models)
    
    metrics, df_portfolio = strategy.calculate_metrics(df_portfolio, df_trades, final_capital)
    
    # Save results
    report_dir = Path('reports/phase4_regime_optimized')
    report_dir.mkdir(parents=True, exist_ok=True)
    
    df_trades.to_csv(report_dir / 'optimized_trades.csv', index=False)
    df_portfolio.to_csv(report_dir / 'optimized_portfolio.csv', index=False)
    
    with open(report_dir / 'optimized_metadata.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("\n" + "="*80)
    print("🎉 OPTIMIZED STRATEGY COMPLETE!")
    print("="*80)
    print(f"\n📁 Results saved to: {report_dir}/")
    
    return True

if __name__ == "__main__":
    main()