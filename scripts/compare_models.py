"""
PHASE 1 - WEEK 1-2: COMPREHENSIVE MODEL COMPARISON
===================================================
Loads all trained models and generates comprehensive comparison:
- Baseline models (Naive, MA, ARIMA, LSTM)
- Classification models (XGBoost, RF, Ensemble)
- Regression models (Baseline XGB, Optimized XGB)

Outputs:
- Unified comparison table
- Visualization dashboard
- Performance ranking
- Recommendations for Phase 2

Author: Crypto ML Project
Date: 2025-11-28
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# =====================================================================
# CONFIGURATION
# =====================================================================
MODELS_DIR = 'models/phase1'
REPORTS_DIR = 'reports/phase1'
DATA_PATH = 'data/processed/bitcoin_complete_features.csv'

print("="*80)
print("PHASE 1: COMPREHENSIVE MODEL COMPARISON")
print("="*80)
print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# =====================================================================
# 1. LOAD METADATA FROM ALL MODELS
# =====================================================================
print("STEP 1: LOADING MODEL METADATA")
print("-" * 80)

# Load baseline metadata
try:
    with open(f"{MODELS_DIR}/baseline_metadata.json", 'r') as f:
        baseline_meta = json.load(f)
    print("✓ Loaded baseline models metadata")
    baseline_available = True
except FileNotFoundError:
    print("⚠️  Baseline metadata not found")
    baseline_available = False
    baseline_meta = {}

# Load classification metadata
try:
    with open(f"{MODELS_DIR}/classification_metadata.json", 'r') as f:
        classification_meta = json.load(f)
    print("✓ Loaded classification models metadata")
    classification_available = True
except FileNotFoundError:
    print("⚠️  Classification metadata not found")
    classification_available = False
    classification_meta = {}

# Load regression metadata
try:
    with open(f"{MODELS_DIR}/regression_metadata.json", 'r') as f:
        regression_meta = json.load(f)
    print("✓ Loaded regression models metadata")
    regression_available = True
except FileNotFoundError:
    print("⚠️  Regression metadata not found")
    regression_available = False
    regression_meta = {}

print(f"\nMetadata Summary:")
print(f"  Baseline models:       {'✓' if baseline_available else '✗'}")
print(f"  Classification models: {'✓' if classification_available else '✗'}")
print(f"  Regression models:     {'✓' if regression_available else '✗'}")

# =====================================================================
# 2. BUILD COMPARISON TABLE
# =====================================================================
print("\n" + "="*80)
print("STEP 2: BUILDING COMPARISON TABLE")
print("-" * 80)

comparison_data = []

# Add baseline models
if baseline_available and 'models' in baseline_meta:
    for model_name, model_data in baseline_meta['models'].items():
        if model_data['available']:
            comparison_data.append({
                'Model Category': 'Baseline',
                'Model Name': model_name.replace('_', ' ').title(),
                'Task': 'Regression',
                'MAE (%)': model_data.get('mae', np.nan),
                'RMSE (%)': model_data.get('rmse', np.nan),
                'R²': model_data.get('r2', np.nan),
                'Accuracy (%)': np.nan,
                'CV Score': np.nan
            })

# Add regression models
if regression_available and 'performance' in regression_meta:
    # Baseline regression
    if 'baseline' in regression_meta['performance']:
        baseline_reg = regression_meta['performance']['baseline']
        comparison_data.append({
            'Model Category': 'ML Regression',
            'Model Name': 'XGBoost (Baseline)',
            'Task': 'Regression',
            'MAE (%)': baseline_reg.get('mae', np.nan),
            'RMSE (%)': baseline_reg.get('rmse', np.nan),
            'R²': baseline_reg.get('r2', np.nan),
            'Accuracy (%)': np.nan,
            'CV Score': np.nan
        })
    
    # Optimized regression
    if 'optimized' in regression_meta['performance']:
        optimized_reg = regression_meta['performance']['optimized']
        comparison_data.append({
            'Model Category': 'ML Regression',
            'Model Name': 'XGBoost (Optimized)',
            'Task': 'Regression',
            'MAE (%)': optimized_reg.get('mae', np.nan),
            'RMSE (%)': optimized_reg.get('rmse', np.nan),
            'R²': optimized_reg.get('r2', np.nan),
            'Accuracy (%)': np.nan,
            'CV Score': np.nan
        })
    
    # Walk-forward
    if 'walk_forward' in regression_meta['performance']:
        wf_reg = regression_meta['performance']['walk_forward']
        comparison_data.append({
            'Model Category': 'ML Regression',
            'Model Name': 'XGBoost (Walk-Forward)',
            'Task': 'Regression',
            'MAE (%)': wf_reg.get('mae', np.nan),
            'RMSE (%)': wf_reg.get('rmse', np.nan),
            'R²': wf_reg.get('r2', np.nan),
            'Accuracy (%)': np.nan,
            'CV Score': np.nan
        })

# Add classification models
if classification_available and 'performance' in classification_meta:
    for model_type in ['xgboost', 'random_forest', 'ensemble']:
        if model_type in classification_meta['performance']:
            model_perf = classification_meta['performance'][model_type]
            comparison_data.append({
                'Model Category': 'Classification',
                'Model Name': model_type.replace('_', ' ').title(),
                'Task': 'Classification',
                'MAE (%)': np.nan,
                'RMSE (%)': np.nan,
                'R²': np.nan,
                'Accuracy (%)': model_perf['test_accuracy'] * 100,
                'CV Score': model_perf.get('cv_mean', np.nan) * 100
            })

# Create DataFrame
comparison_df = pd.DataFrame(comparison_data)

print("\n" + "="*80)
print("MODEL COMPARISON TABLE")
print("="*80)
print(comparison_df.to_string(index=False))
print()

# =====================================================================
# 3. PERFORMANCE RANKING
# =====================================================================
print("\n" + "="*80)
print("STEP 3: PERFORMANCE RANKING")
print("-" * 80)

# Rank regression models by MAE
regression_models = comparison_df[comparison_df['Task'] == 'Regression'].copy()
if len(regression_models) > 0:
    regression_models = regression_models.sort_values('MAE (%)')
    print("\n📊 REGRESSION MODELS (Ranked by MAE):")
    print("-" * 80)
    for idx, row in regression_models.iterrows():
        print(f"   {row['Model Name']:30s} | MAE: {row['MAE (%)']:6.4f}% | R²: {row['R²']:7.4f}")

# Rank classification models by Accuracy
classification_models = comparison_df[comparison_df['Task'] == 'Classification'].copy()
if len(classification_models) > 0:
    classification_models = classification_models.sort_values('Accuracy (%)', ascending=False)
    print("\n📊 CLASSIFICATION MODELS (Ranked by Accuracy):")
    print("-" * 80)
    for idx, row in classification_models.iterrows():
        print(f"   {row['Model Name']:30s} | Acc: {row['Accuracy (%)']:5.2f}% | CV: {row['CV Score']:5.2f}%")

# Best performers
best_regression = regression_models.iloc[0] if len(regression_models) > 0 else None
best_classification = classification_models.iloc[0] if len(classification_models) > 0 else None

print("\n" + "="*80)
print("🏆 BEST PERFORMERS")
print("="*80)
if best_regression is not None:
    print(f"\n   REGRESSION: {best_regression['Model Name']}")
    print(f"      MAE:  {best_regression['MAE (%)']:.4f}%")
    print(f"      RMSE: {best_regression['RMSE (%)']:.4f}%")
    print(f"      R²:   {best_regression['R²']:.4f}")

if best_classification is not None:
    print(f"\n   CLASSIFICATION: {best_classification['Model Name']}")
    print(f"      Accuracy: {best_classification['Accuracy (%)']:.2f}%")
    print(f"      CV Score: {best_classification['CV Score']:.2f}%")

# =====================================================================
# 4. VISUALIZATION DASHBOARD
# =====================================================================
print("\n" + "="*80)
print("STEP 4: GENERATING VISUALIZATION DASHBOARD")
print("-" * 80)

# Figure 1: Comprehensive Comparison
fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Regression MAE Comparison
ax1 = fig.add_subplot(gs[0, 0])
if len(regression_models) > 0:
    reg_data = regression_models.sort_values('MAE (%)')
    colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(reg_data)))
    ax1.barh(range(len(reg_data)), reg_data['MAE (%)'], color=colors)
    ax1.set_yticks(range(len(reg_data)))
    ax1.set_yticklabels(reg_data['Model Name'], fontsize=9)
    ax1.set_xlabel('MAE (%)')
    ax1.set_title('Regression: MAE Comparison (Lower is Better)')
    ax1.invert_yaxis()
    ax1.grid(axis='x', alpha=0.3)

# 2. Regression R² Comparison
ax2 = fig.add_subplot(gs[0, 1])
if len(regression_models) > 0:
    reg_data = regression_models.sort_values('R²', ascending=False)
    colors = ['green' if x > 0 else 'red' for x in reg_data['R²']]
    ax2.barh(range(len(reg_data)), reg_data['R²'], color=colors, alpha=0.7)
    ax2.set_yticks(range(len(reg_data)))
    ax2.set_yticklabels(reg_data['Model Name'], fontsize=9)
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax2.set_xlabel('R² Score')
    ax2.set_title('Regression: R² Comparison (Higher is Better)')
    ax2.invert_yaxis()
    ax2.grid(axis='x', alpha=0.3)

# 3. Classification Accuracy Comparison
ax3 = fig.add_subplot(gs[0, 2])
if len(classification_models) > 0:
    clf_data = classification_models.sort_values('Accuracy (%)', ascending=False)
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(clf_data)))
    ax3.barh(range(len(clf_data)), clf_data['Accuracy (%)'], color=colors)
    ax3.set_yticks(range(len(clf_data)))
    ax3.set_yticklabels(clf_data['Model Name'], fontsize=9)
    ax3.set_xlabel('Accuracy (%)')
    ax3.set_title('Classification: Accuracy Comparison')
    ax3.invert_yaxis()
    ax3.grid(axis='x', alpha=0.3)
    # Add baseline line (33.3% for 3 classes)
    ax3.axvline(x=33.3, color='red', linestyle='--', linewidth=2, label='Random (33.3%)')
    ax3.legend()

# 4. MAE vs R² Scatter (Regression)
ax4 = fig.add_subplot(gs[1, 0])
if len(regression_models) > 0:
    scatter = ax4.scatter(regression_models['MAE (%)'], regression_models['R²'], 
                         s=200, alpha=0.6, c=range(len(regression_models)), cmap='viridis')
    for idx, row in regression_models.iterrows():
        ax4.annotate(row['Model Name'], 
                    (row['MAE (%)'], row['R²']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, alpha=0.8)
    ax4.set_xlabel('MAE (%)')
    ax4.set_ylabel('R² Score')
    ax4.set_title('Regression: MAE vs R² Trade-off')
    ax4.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax4.grid(alpha=0.3)

# 5. Accuracy vs CV Score (Classification)
ax5 = fig.add_subplot(gs[1, 1])
if len(classification_models) > 0:
    valid_clf = classification_models.dropna(subset=['CV Score'])
    if len(valid_clf) > 0:
        scatter = ax5.scatter(valid_clf['Accuracy (%)'], valid_clf['CV Score'],
                            s=200, alpha=0.6, c=range(len(valid_clf)), cmap='plasma')
        for idx, row in valid_clf.iterrows():
            ax5.annotate(row['Model Name'],
                        (row['Accuracy (%)'], row['CV Score']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, alpha=0.8)
        ax5.plot([0, 100], [0, 100], 'r--', linewidth=1, alpha=0.5, label='Perfect Agreement')
        ax5.set_xlabel('Test Accuracy (%)')
        ax5.set_ylabel('CV Score (%)')
        ax5.set_title('Classification: Generalization (Test vs CV)')
        ax5.legend()
        ax5.grid(alpha=0.3)

# 6. Model Complexity (feature count)
ax6 = fig.add_subplot(gs[1, 2])
model_complexity = []
if classification_available and 'n_features' in classification_meta:
    model_complexity.append(['Classification', classification_meta['n_features']])
if regression_available and 'n_features' in regression_meta:
    model_complexity.append(['Regression', regression_meta['n_features']])
if len(model_complexity) > 0:
    complexity_df = pd.DataFrame(model_complexity, columns=['Model Type', 'Features'])
    ax6.bar(complexity_df['Model Type'], complexity_df['Features'], 
           color=['#3498db', '#e74c3c'], alpha=0.7)
    ax6.set_ylabel('Number of Features')
    ax6.set_title('Model Complexity (Feature Count)')
    ax6.grid(axis='y', alpha=0.3)

# 7. Training Data Size
ax7 = fig.add_subplot(gs[2, 0])
data_sizes = []
if classification_available and 'n_train' in classification_meta:
    data_sizes.append(['Classification', classification_meta['n_train'], classification_meta['n_test']])
if regression_available and 'n_train' in regression_meta:
    data_sizes.append(['Regression', regression_meta['n_train'], regression_meta['n_test']])
if len(data_sizes) > 0:
    sizes_df = pd.DataFrame(data_sizes, columns=['Model', 'Train', 'Test'])
    x = np.arange(len(sizes_df))
    width = 0.35
    ax7.bar(x - width/2, sizes_df['Train'], width, label='Train', alpha=0.8)
    ax7.bar(x + width/2, sizes_df['Test'], width, label='Test', alpha=0.8)
    ax7.set_xticks(x)
    ax7.set_xticklabels(sizes_df['Model'])
    ax7.set_ylabel('Number of Records')
    ax7.set_title('Training vs Test Set Size')
    ax7.legend()
    ax7.grid(axis='y', alpha=0.3)

# 8. Performance Summary Table (Text)
ax8 = fig.add_subplot(gs[2, 1:])
ax8.axis('off')

summary_text = "📊 PHASE 1 MODEL COMPARISON SUMMARY\n\n"

if best_regression is not None:
    summary_text += f"🏆 BEST REGRESSION MODEL: {best_regression['Model Name']}\n"
    summary_text += f"   MAE: {best_regression['MAE (%)']:.4f}% | RMSE: {best_regression['RMSE (%)']:.4f}% | R²: {best_regression['R²']:.4f}\n\n"

if best_classification is not None:
    summary_text += f"🏆 BEST CLASSIFICATION MODEL: {best_classification['Model Name']}\n"
    summary_text += f"   Accuracy: {best_classification['Accuracy (%)']:.2f}% (vs 33.3% random)\n"
    summary_text += f"   CV Score: {best_classification['CV Score']:.2f}%\n\n"

summary_text += f"📈 KEY INSIGHTS:\n"
summary_text += f"   • Total models evaluated: {len(comparison_df)}\n"

if baseline_available and classification_available:
    baseline_best = comparison_df[comparison_df['Model Category'] == 'Baseline']['MAE (%)'].min()
    ml_best = comparison_df[comparison_df['Model Category'].str.contains('ML')]['MAE (%)'].min()
    improvement = (baseline_best - ml_best) / baseline_best * 100
    summary_text += f"   • ML improvement over baseline: {improvement:.1f}%\n"

if classification_available and 'baseline_accuracy' in classification_meta:
    clf_improvement = (best_classification['Accuracy (%)'] - classification_meta['baseline_accuracy'] * 100)
    summary_text += f"   • Classification lift: +{clf_improvement:.1f}% above majority\n"

summary_text += f"\n✅ RECOMMENDATIONS FOR PHASE 2:\n"
summary_text += f"   1. Ensemble best regression + classification\n"
summary_text += f"   2. Implement backtesting framework\n"
summary_text += f"   3. Add confidence scoring\n"
summary_text += f"   4. Feature engineering (sentiment momentum)\n"

ax8.text(0.05, 0.95, summary_text, 
        transform=ax8.transAxes,
        fontsize=10,
        verticalalignment='top',
        fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

plt.suptitle('PHASE 1: COMPREHENSIVE MODEL COMPARISON DASHBOARD', 
            fontsize=16, fontweight='bold', y=0.995)

dashboard_path = f"{REPORTS_DIR}/comprehensive_comparison_dashboard.png"
plt.savefig(dashboard_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {dashboard_path}")
plt.close()

# =====================================================================
# 5. SAVE UNIFIED RESULTS
# =====================================================================
print("\n" + "="*80)
print("STEP 5: SAVING UNIFIED RESULTS")
print("-" * 80)

# Save comparison table
comparison_path = f"{REPORTS_DIR}/model_comparison_table.csv"
comparison_df.to_csv(comparison_path, index=False)
print(f"✓ Saved: {comparison_path}")

# Save summary report
summary = {
    'date_generated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'total_models': len(comparison_df),
    'best_regression': {
        'name': best_regression['Model Name'] if best_regression is not None else None,
        'mae': float(best_regression['MAE (%)']) if best_regression is not None else None,
        'r2': float(best_regression['R²']) if best_regression is not None else None
    } if best_regression is not None else None,
    'best_classification': {
        'name': best_classification['Model Name'] if best_classification is not None else None,
        'accuracy': float(best_classification['Accuracy (%)']) if best_classification is not None else None,
        'cv_score': float(best_classification['CV Score']) if best_classification is not None else None
    } if best_classification is not None else None,
    'phase_1_complete': True,
    'recommendations': [
        "Ensemble best models from classification and regression",
        "Implement backtesting framework with transaction costs",
        "Add confidence scoring based on model agreement",
        "Engineer advanced features (sentiment momentum, volatility regimes)",
        "Deploy decision support system with FastAPI"
    ]
}

summary_path = f"{REPORTS_DIR}/phase1_summary.json"
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"✓ Saved: {summary_path}")

# =====================================================================
# FINAL SUMMARY
# =====================================================================
print("\n" + "="*80)
print("PHASE 1 MODEL COMPARISON COMPLETED")
print("="*80)

print(f"\n📊 FINAL SUMMARY:")
print(f"\n   Models Evaluated: {len(comparison_df)}")
print(f"   - Baseline:       {len(comparison_df[comparison_df['Model Category'] == 'Baseline'])}")
print(f"   - Regression:     {len(regression_models)}")
print(f"   - Classification: {len(classification_models)}")

if best_regression is not None:
    print(f"\n   🏆 Best Regression:     {best_regression['Model Name']}")
    print(f"      MAE: {best_regression['MAE (%)']:.4f}%")

if best_classification is not None:
    print(f"\n   🏆 Best Classification: {best_classification['Model Name']}")
    print(f"      Accuracy: {best_classification['Accuracy (%)']:.2f}%")

print(f"\n✅ PHASE 1 COMPLETE - Ready for Phase 2!")
print(f"\n   Next Steps:")
print(f"   1. Review dashboard: {dashboard_path}")
print(f"   2. Check summary: {summary_path}")
print(f"   3. Proceed to Phase 2: Ensemble & Backtesting")

print(f"\n✓ All results saved to: {REPORTS_DIR}/")
print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)