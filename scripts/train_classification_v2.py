"""
PHASE 1 - WEEK 1: TIME SERIES CLASSIFICATION MODEL (FIXED)
===========================================================
Target: Predict market direction (UP/DOWN/SIDEWAYS)
Models: XGBoost + Random Forest with ensemble
Validation: TimeSeriesSplit (5-fold)

FIX: Dynamic threshold based on data distribution (33rd percentile)

Author: Crypto ML Project
Date: 2025-11-29
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# =====================================================================
# CONFIGURATION
# =====================================================================
DATA_PATH = 'data/processed/bitcoin_complete_features.csv'
MODELS_DIR = 'models/phase1'
REPORTS_DIR = 'reports/phase1'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

print("="*80)
print("PHASE 1: TIME SERIES CLASSIFICATION MODEL (FIXED)")
print("="*80)
print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Data Path: {DATA_PATH}")
print()

# =====================================================================
# 1. LOAD & PREPARE DATA
# =====================================================================
print("STEP 1: LOADING DATA & DETERMINING OPTIMAL THRESHOLDS")
print("-" * 80)

df = pd.read_csv(DATA_PATH)
print(f"✓ Loaded {len(df)} records from {DATA_PATH}")
print(f"✓ Columns: {df.shape[1]}")
print(f"✓ Date range: {df['date'].min()} to {df['date'].max()}")

# Analyze returns distribution
returns = df['returns'].dropna()
print(f"\n📊 Returns Distribution:")
print(f"   Mean: {returns.mean():.4f}%")
print(f"   Std:  {returns.std():.4f}%")
print(f"   Min:  {returns.min():.4f}%")
print(f"   Max:  {returns.max():.4f}%")

# Calculate dynamic thresholds (33rd percentile for balanced classes)
UP_THRESHOLD = returns.quantile(0.67)  # Top 33%
DOWN_THRESHOLD = returns.quantile(0.33)  # Bottom 33%

print(f"\n🎯 Dynamic Thresholds (for balanced classes):")
print(f"   UP:   > {UP_THRESHOLD:.4f}%  (top 33%)")
print(f"   DOWN: < {DOWN_THRESHOLD:.4f}%  (bottom 33%)")
print(f"   SIDEWAYS: between {DOWN_THRESHOLD:.4f}% and {UP_THRESHOLD:.4f}%")

# Create classification target with dynamic thresholds
df['direction'] = pd.cut(
    df['returns'],
    bins=[-np.inf, DOWN_THRESHOLD, UP_THRESHOLD, np.inf],
    labels=['DOWN', 'SIDEWAYS', 'UP']
)

# Check class distribution
class_dist = df['direction'].value_counts()
print(f"\nClass Distribution:")
for label, count in class_dist.items():
    pct = count / len(df) * 100
    print(f"  {label:10s}: {count:4d} ({pct:5.1f}%)")

# Check for severe class imbalance
min_class_ratio = class_dist.min() / class_dist.max()
if min_class_ratio < 0.2:
    print("\n⚠️  WARNING: Severe class imbalance detected!")
    print("   Using class_weight='balanced' in models")
    use_class_weight = True
else:
    print("\n✓ Class distribution is acceptable")
    use_class_weight = False

# =====================================================================
# 2. FEATURE ENGINEERING & SELECTION
# =====================================================================
print("\n" + "="*80)
print("STEP 2: FEATURE ENGINEERING")
print("-" * 80)

# Define feature groups
PRICE_FEATURES = ['price', 'market_cap', 'volume']
TECHNICAL_FEATURES = [col for col in df.columns if any(x in col for x in [
    'sma', 'ema', 'rsi', 'macd', 'bb', 'momentum', 'volatility', 'volume_sma'
])]
LAG_FEATURES = [col for col in df.columns if 'lag' in col or 'ratio' in col]
TIME_FEATURES = ['day_of_week', 'day_of_month', 'month', 'quarter', 'is_weekend', 
                 'day_sin', 'day_cos', 'month_sin', 'month_cos']
SENTIMENT_FEATURES = ['fear_greed_value', 'trends_score']

# Combine all features
all_features = (PRICE_FEATURES + TECHNICAL_FEATURES + 
                LAG_FEATURES + TIME_FEATURES + SENTIMENT_FEATURES)

# Filter to only existing columns
feature_cols = [col for col in all_features if col in df.columns]

print(f"✓ Total features selected: {len(feature_cols)}")
print(f"  - Price features: {len([c for c in feature_cols if c in PRICE_FEATURES])}")
print(f"  - Technical indicators: {len([c for c in feature_cols if c in TECHNICAL_FEATURES])}")
print(f"  - Lag features: {len([c for c in feature_cols if c in LAG_FEATURES])}")
print(f"  - Time features: {len([c for c in feature_cols if c in TIME_FEATURES])}")
print(f"  - Sentiment features: {len([c for c in feature_cols if c in SENTIMENT_FEATURES])}")

# Remove rows with NaN in features or target
df_clean = df.dropna(subset=feature_cols + ['direction'])
print(f"\n✓ Cleaned data: {len(df_clean)} records (removed {len(df) - len(df_clean)} NaN rows)")

# =====================================================================
# 3. TRAIN-TEST SPLIT (TIME-AWARE)
# =====================================================================
print("\n" + "="*80)
print("STEP 3: TRAIN-TEST SPLIT (CHRONOLOGICAL)")
print("-" * 80)

# Use 80-20 split, respecting time order
train_size = int(len(df_clean) * 0.8)
train_df = df_clean.iloc[:train_size].copy()
test_df = df_clean.iloc[train_size:].copy()

print(f"✓ Train set: {len(train_df)} records ({train_df['date'].min()} to {train_df['date'].max()})")
print(f"✓ Test set:  {len(test_df)} records ({test_df['date'].min()} to {test_df['date'].max()})")

# Extract X, y
X_train = train_df[feature_cols].values
y_train = train_df['direction'].values
X_test = test_df[feature_cols].values
y_test = test_df['direction'].values

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n✓ Feature scaling completed")
print(f"  Feature mean: {X_train_scaled.mean():.4f}")
print(f"  Feature std:  {X_train_scaled.std():.4f}")

# =====================================================================
# 4. MODEL TRAINING - XGBOOST CLASSIFIER
# =====================================================================
print("\n" + "="*80)
print("STEP 4: TRAINING XGBOOST CLASSIFIER")
print("-" * 80)

# Encode labels (DOWN=0, SIDEWAYS=1, UP=2)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)
y_test_encoded = le.transform(y_test)

# Calculate class weights if needed
if use_class_weight:
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight('balanced', y_train_encoded)
    print("✓ Using balanced class weights")
else:
    sample_weights = None

# XGBoost with class balancing
xgb_clf = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_SEED,
    eval_metric='mlogloss',
    use_label_encoder=False
)

print("Training XGBoost...")
xgb_clf.fit(X_train_scaled, y_train_encoded, sample_weight=sample_weights)
print("✓ XGBoost training completed")

# Predictions
y_pred_xgb = xgb_clf.predict(X_test_scaled)
y_pred_proba_xgb = xgb_clf.predict_proba(X_test_scaled)

# Metrics
acc_xgb = accuracy_score(y_test_encoded, y_pred_xgb)
print(f"\n✓ XGBoost Test Accuracy: {acc_xgb:.4f} ({acc_xgb*100:.2f}%)")

# =====================================================================
# 5. MODEL TRAINING - RANDOM FOREST CLASSIFIER
# =====================================================================
print("\n" + "="*80)
print("STEP 5: TRAINING RANDOM FOREST CLASSIFIER")
print("-" * 80)

rf_clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=RANDOM_SEED,
    class_weight='balanced' if use_class_weight else None,
    n_jobs=-1
)

print("Training Random Forest...")
rf_clf.fit(X_train_scaled, y_train_encoded)
print("✓ Random Forest training completed")

# Predictions
y_pred_rf = rf_clf.predict(X_test_scaled)
y_pred_proba_rf = rf_clf.predict_proba(X_test_scaled)

# Metrics
acc_rf = accuracy_score(y_test_encoded, y_pred_rf)
print(f"\n✓ Random Forest Test Accuracy: {acc_rf:.4f} ({acc_rf*100:.2f}%)")

# =====================================================================
# 6. ENSEMBLE - VOTING CLASSIFIER
# =====================================================================
print("\n" + "="*80)
print("STEP 6: ENSEMBLE MODEL (SOFT VOTING)")
print("-" * 80)

# Average probabilities
y_pred_proba_ensemble = (y_pred_proba_xgb + y_pred_proba_rf) / 2
y_pred_ensemble = np.argmax(y_pred_proba_ensemble, axis=1)

# Calculate confidence (max probability)
confidence_scores = np.max(y_pred_proba_ensemble, axis=1)

# Metrics
acc_ensemble = accuracy_score(y_test_encoded, y_pred_ensemble)
print(f"✓ Ensemble Test Accuracy: {acc_ensemble:.4f} ({acc_ensemble*100:.2f}%)")
print(f"✓ Average Confidence: {confidence_scores.mean():.4f}")

# =====================================================================
# 7. DETAILED EVALUATION
# =====================================================================
print("\n" + "="*80)
print("STEP 7: DETAILED EVALUATION")
print("-" * 80)

# Classification report for best model (ensemble)
print("\nClassification Report (Ensemble):")
print("-" * 80)
print(classification_report(y_test_encoded, y_pred_ensemble, target_names=le.classes_))

# Per-class metrics
precision, recall, f1, support = precision_recall_fscore_support(
    y_test_encoded, y_pred_ensemble, labels=[0, 1, 2]
)

print("\nPer-Class Performance:")
print("-" * 80)
for i, label in enumerate(le.classes_):
    print(f"{label:10s}: P={precision[i]:.3f} | R={recall[i]:.3f} | F1={f1[i]:.3f} | Support={support[i]}")

# Baseline comparison
baseline_acc = max(class_dist) / len(df_clean)
print(f"\n✓ Baseline (predict majority): {baseline_acc:.4f} ({baseline_acc*100:.2f}%)")
print(f"✓ Improvement over baseline: +{(acc_ensemble - baseline_acc)*100:.2f}%")

# =====================================================================
# 8. CROSS-VALIDATION WITH TIMESERIESSPLIT
# =====================================================================
print("\n" + "="*80)
print("STEP 8: CROSS-VALIDATION (TimeSeriesSplit)")
print("-" * 80)

tscv = TimeSeriesSplit(n_splits=5)
cv_scores_xgb = []
cv_scores_rf = []
cv_scores_ensemble = []

print("Running 5-fold TimeSeriesSplit CV...")

for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train_scaled), 1):
    X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
    y_tr, y_val = y_train_encoded[train_idx], y_train_encoded[val_idx]
    
    # Calculate sample weights for fold if needed
    if use_class_weight:
        fold_weights = compute_sample_weight('balanced', y_tr)
    else:
        fold_weights = None
    
    # XGBoost
    xgb_cv = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=RANDOM_SEED, eval_metric='mlogloss',
        use_label_encoder=False
    )
    xgb_cv.fit(X_tr, y_tr, sample_weight=fold_weights)
    score_xgb = xgb_cv.score(X_val, y_val)
    cv_scores_xgb.append(score_xgb)
    
    # Random Forest
    rf_cv = RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=RANDOM_SEED,
        class_weight='balanced' if use_class_weight else None, n_jobs=-1
    )
    rf_cv.fit(X_tr, y_tr)
    score_rf = rf_cv.score(X_val, y_val)
    cv_scores_rf.append(score_rf)
    
    # Ensemble
    proba_xgb = xgb_cv.predict_proba(X_val)
    proba_rf = rf_cv.predict_proba(X_val)
    proba_ens = (proba_xgb + proba_rf) / 2
    pred_ens = np.argmax(proba_ens, axis=1)
    score_ens = accuracy_score(y_val, pred_ens)
    cv_scores_ensemble.append(score_ens)
    
    print(f"  Fold {fold}: XGB={score_xgb:.4f} | RF={score_rf:.4f} | Ensemble={score_ens:.4f}")

print("\nCross-Validation Summary:")
print("-" * 80)
print(f"XGBoost:      {np.mean(cv_scores_xgb):.4f} ± {np.std(cv_scores_xgb):.4f}")
print(f"Random Forest: {np.mean(cv_scores_rf):.4f} ± {np.std(cv_scores_rf):.4f}")
print(f"Ensemble:     {np.mean(cv_scores_ensemble):.4f} ± {np.std(cv_scores_ensemble):.4f}")

# =====================================================================
# 9. VISUALIZATION
# =====================================================================
print("\n" + "="*80)
print("STEP 9: GENERATING VISUALIZATIONS")
print("-" * 80)

# Figure 1: Confusion Matrix
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (y_pred, title) in enumerate([
    (y_pred_xgb, 'XGBoost'),
    (y_pred_rf, 'Random Forest'),
    (y_pred_ensemble, 'Ensemble')
]):
    cm = confusion_matrix(y_test_encoded, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=le.classes_, yticklabels=le.classes_,
                ax=axes[idx])
    axes[idx].set_title(f'{title} Confusion Matrix')
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')

plt.tight_layout()
cm_path = f"{REPORTS_DIR}/confusion_matrices.png"
plt.savefig(cm_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {cm_path}")
plt.close()

# Figure 2: Feature Importance (XGBoost)
fig, ax = plt.subplots(figsize=(12, 8))
feature_importance = xgb_clf.feature_importances_
sorted_idx = np.argsort(feature_importance)[-20:]  # Top 20

ax.barh(range(len(sorted_idx)), feature_importance[sorted_idx])
ax.set_yticks(range(len(sorted_idx)))
ax.set_yticklabels([feature_cols[i] for i in sorted_idx])
ax.set_xlabel('Feature Importance')
ax.set_title('Top 20 Features - XGBoost Classifier')
plt.tight_layout()
fi_path = f"{REPORTS_DIR}/feature_importance_classification.png"
plt.savefig(fi_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {fi_path}")
plt.close()

# Figure 3: Confidence Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Confidence by class
for i, label in enumerate(le.classes_):
    mask = y_pred_ensemble == i
    axes[0].hist(confidence_scores[mask], bins=20, alpha=0.6, label=label)
axes[0].set_xlabel('Confidence Score')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Confidence Distribution by Predicted Class')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Confidence vs Accuracy
conf_bins = np.linspace(0.3, 1.0, 8)
bin_acc = []
bin_centers = []
for i in range(len(conf_bins)-1):
    mask = (confidence_scores >= conf_bins[i]) & (confidence_scores < conf_bins[i+1])
    if mask.sum() > 0:
        bin_acc.append(accuracy_score(y_test_encoded[mask], y_pred_ensemble[mask]))
        bin_centers.append((conf_bins[i] + conf_bins[i+1]) / 2)

axes[1].plot(bin_centers, bin_acc, marker='o', linewidth=2)
axes[1].set_xlabel('Confidence Score')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Accuracy vs Confidence Score')
axes[1].grid(alpha=0.3)
axes[1].set_ylim([0, 1])

plt.tight_layout()
conf_path = f"{REPORTS_DIR}/confidence_analysis.png"
plt.savefig(conf_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {conf_path}")
plt.close()

# Figure 4: CV Scores Comparison
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(1, 6)
width = 0.25

ax.bar(x - width, cv_scores_xgb, width, label='XGBoost', alpha=0.8)
ax.bar(x, cv_scores_rf, width, label='Random Forest', alpha=0.8)
ax.bar(x + width, cv_scores_ensemble, width, label='Ensemble', alpha=0.8)

ax.set_xlabel('Fold')
ax.set_ylabel('Accuracy')
ax.set_title('Cross-Validation Scores (TimeSeriesSplit)')
ax.set_xticks(x)
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
cv_path = f"{REPORTS_DIR}/cv_scores_comparison.png"
plt.savefig(cv_path, dpi=150, bbox_inches='tight')
print(f"✓ Saved: {cv_path}")
plt.close()

# =====================================================================
# 10. SAVE MODELS & ARTIFACTS
# =====================================================================
print("\n" + "="*80)
print("STEP 10: SAVING MODELS & ARTIFACTS")
print("-" * 80)

# Save XGBoost
xgb_clf.save_model(f"{MODELS_DIR}/xgboost_classifier.json")
print(f"✓ Saved: {MODELS_DIR}/xgboost_classifier.json")

# Save Random Forest
import joblib
joblib.dump(rf_clf, f"{MODELS_DIR}/random_forest_classifier.pkl")
print(f"✓ Saved: {MODELS_DIR}/random_forest_classifier.pkl")

# Save scaler
joblib.dump(scaler, f"{MODELS_DIR}/scaler_classification.pkl")
print(f"✓ Saved: {MODELS_DIR}/scaler_classification.pkl")

# Save label encoder
joblib.dump(le, f"{MODELS_DIR}/label_encoder.pkl")
print(f"✓ Saved: {MODELS_DIR}/label_encoder.pkl")

# Save metadata
metadata = {
    'date_trained': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'data_path': DATA_PATH,
    'n_train': len(train_df),
    'n_test': len(test_df),
    'n_features': len(feature_cols),
    'features': feature_cols,
    'thresholds': {
        'up': float(UP_THRESHOLD),
        'down': float(DOWN_THRESHOLD),
        'method': 'dynamic_33rd_percentile'
    },
    'class_distribution_train': {
        label: int(count) for label, count in train_df['direction'].value_counts().items()
    },
    'performance': {
        'xgboost': {
            'test_accuracy': float(acc_xgb),
            'cv_mean': float(np.mean(cv_scores_xgb)),
            'cv_std': float(np.std(cv_scores_xgb))
        },
        'random_forest': {
            'test_accuracy': float(acc_rf),
            'cv_mean': float(np.mean(cv_scores_rf)),
            'cv_std': float(np.std(cv_scores_rf))
        },
        'ensemble': {
            'test_accuracy': float(acc_ensemble),
            'cv_mean': float(np.mean(cv_scores_ensemble)),
            'cv_std': float(np.std(cv_scores_ensemble)),
            'avg_confidence': float(confidence_scores.mean())
        }
    },
    'baseline_accuracy': float(baseline_acc),
    'improvement_over_baseline': float((acc_ensemble - baseline_acc) * 100)
}

with open(f"{MODELS_DIR}/classification_metadata.json", 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"✓ Saved: {MODELS_DIR}/classification_metadata.json")

# Save predictions for analysis
results_df = test_df[['date', 'price', 'returns', 'direction']].copy()
results_df['predicted'] = le.inverse_transform(y_pred_ensemble)
results_df['confidence'] = confidence_scores
results_df['correct'] = results_df['direction'] == results_df['predicted']

results_path = f"{REPORTS_DIR}/classification_predictions.csv"
results_df.to_csv(results_path, index=False)
print(f"✓ Saved: {results_path}")

# =====================================================================
# FINAL SUMMARY
# =====================================================================
print("\n" + "="*80)
print("CLASSIFICATION MODEL TRAINING COMPLETED")
print("="*80)
print(f"\n📊 FINAL PERFORMANCE SUMMARY:")
print(f"   XGBoost:      {acc_xgb*100:.2f}% (CV: {np.mean(cv_scores_xgb)*100:.2f}% ± {np.std(cv_scores_xgb)*100:.2f}%)")
print(f"   Random Forest: {acc_rf*100:.2f}% (CV: {np.mean(cv_scores_rf)*100:.2f}% ± {np.std(cv_scores_rf)*100:.2f}%)")
print(f"   Ensemble:     {acc_ensemble*100:.2f}% (CV: {np.mean(cv_scores_ensemble)*100:.2f}% ± {np.std(cv_scores_ensemble)*100:.2f}%)")
print(f"\n   Baseline (majority): {baseline_acc*100:.2f}%")
print(f"   Improvement: +{(acc_ensemble - baseline_acc)*100:.2f}%")
print(f"   Average Confidence: {confidence_scores.mean()*100:.1f}%")
print(f"\n   Dynamic Thresholds Used:")
print(f"   - UP:   > {UP_THRESHOLD:.4f}%")
print(f"   - DOWN: < {DOWN_THRESHOLD:.4f}%")
print(f"\n✓ Models saved to: {MODELS_DIR}/")
print(f"✓ Reports saved to: {REPORTS_DIR}/")
print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)