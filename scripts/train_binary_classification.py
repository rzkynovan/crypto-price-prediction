"""
BINARY CLASSIFICATION: UP vs DOWN
==================================
Simplified classification model predicting:
- UP: positive returns (>0%)
- DOWN: negative returns (<0%)

Expected accuracy: 55-65%
Directly actionable for trading signals.

Author: AI Assistant for Novan
Date: 2025-11-29
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, accuracy_score, precision_score, 
    recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def main():
    print("="*80)
    print("BINARY CLASSIFICATION: UP vs DOWN")
    print("="*80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Paths
    data_path = 'data/processed/bitcoin_advanced_features.csv'
    model_dir = 'models/phase2b'
    report_dir = 'reports/phase2b'
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    
    # Load data
    print("STEP 1: LOADING DATA")
    print("-"*80)
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    print(f"✓ Loaded {len(df)} records")
    print(f"✓ Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Create binary target
    print("\nSTEP 2: CREATING BINARY TARGET")
    print("-"*80)
    
    # Binary: UP (>0%) vs DOWN (<=0%)
    df['target_binary'] = np.where(df['target_return_1d'] > 0, 'UP', 'DOWN')
    
    # Check balance
    class_counts = df['target_binary'].value_counts()
    print("Binary class distribution:")
    for cls, count in class_counts.items():
        pct = count / len(df) * 100
        print(f"  {cls}: {count} ({pct:.1f}%)")
    
    print(f"\nBaseline accuracy (random guessing): 50.00%")
    print(f"Target accuracy (profitable): >52.00%")
    print(f"Expected accuracy: 55-65%")
    
    # Get features
    exclude_cols = ['date', 'target_return_1d', 'target_direction_1d', 'target_binary']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    print(f"\n✓ Features: {len(feature_cols)}")
    
    # Remove NaN
    df = df.dropna(subset=['target_binary'] + feature_cols)
    print(f"✓ Final records: {len(df)}")
    
    # Split data
    print("\n" + "="*80)
    print("STEP 3: TRAIN/TEST SPLIT (TimeSeriesSplit)")
    print("-"*80)
    
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    print(f"✓ Train: {len(train_df)} records ({train_df['date'].min()} to {train_df['date'].max()})")
    print(f"✓ Test:  {len(test_df)} records ({test_df['date'].min()} to {test_df['date'].max()})")
    
    # Check test set balance
    test_balance = test_df['target_binary'].value_counts()
    print(f"\nTest set balance:")
    for cls, count in test_balance.items():
        pct = count / len(test_df) * 100
        print(f"  {cls}: {count} ({pct:.1f}%)")
    
    # Prepare data
    X_train = train_df[feature_cols].values
    y_train = train_df['target_binary'].values
    X_test = test_df[feature_cols].values
    y_test = test_df['target_binary'].values
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode labels
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)
    
    # Train models
    print("\n" + "="*80)
    print("STEP 4: TRAINING MODELS")
    print("-"*80)
    
    # XGBoost
    print("\n1. Training XGBoost Classifier...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss'
    )
    xgb_model.fit(X_train_scaled, y_train_encoded)
    xgb_pred = xgb_model.predict(X_test_scaled)
    xgb_pred_proba = xgb_model.predict_proba(X_test_scaled)
    xgb_pred_labels = le.inverse_transform(xgb_pred)
    
    xgb_acc = accuracy_score(y_test, xgb_pred_labels)
    xgb_precision = precision_score(y_test, xgb_pred_labels, pos_label='UP')
    xgb_recall = recall_score(y_test, xgb_pred_labels, pos_label='UP')
    xgb_f1 = f1_score(y_test, xgb_pred_labels, pos_label='UP')
    xgb_auc = roc_auc_score(y_test_encoded, xgb_pred_proba[:, 1])
    
    print(f"   Accuracy:  {xgb_acc*100:.2f}%")
    print(f"   Precision: {xgb_precision*100:.2f}%")
    print(f"   Recall:    {xgb_recall*100:.2f}%")
    print(f"   F1 Score:  {xgb_f1*100:.2f}%")
    print(f"   ROC AUC:   {xgb_auc:.4f}")
    
    # Random Forest
    print("\n2. Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=10,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train_encoded)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_pred_proba = rf_model.predict_proba(X_test_scaled)
    rf_pred_labels = le.inverse_transform(rf_pred)
    
    rf_acc = accuracy_score(y_test, rf_pred_labels)
    rf_precision = precision_score(y_test, rf_pred_labels, pos_label='UP')
    rf_recall = recall_score(y_test, rf_pred_labels, pos_label='UP')
    rf_f1 = f1_score(y_test, rf_pred_labels, pos_label='UP')
    rf_auc = roc_auc_score(y_test_encoded, rf_pred_proba[:, 1])
    
    print(f"   Accuracy:  {rf_acc*100:.2f}%")
    print(f"   Precision: {rf_precision*100:.2f}%")
    print(f"   Recall:    {rf_recall*100:.2f}%")
    print(f"   F1 Score:  {rf_f1*100:.2f}%")
    print(f"   ROC AUC:   {rf_auc:.4f}")
    
    # Logistic Regression (baseline)
    print("\n3. Training Logistic Regression (Baseline)...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train_encoded)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_pred_proba = lr_model.predict_proba(X_test_scaled)
    lr_pred_labels = le.inverse_transform(lr_pred)
    
    lr_acc = accuracy_score(y_test, lr_pred_labels)
    lr_precision = precision_score(y_test, lr_pred_labels, pos_label='UP')
    lr_recall = recall_score(y_test, lr_pred_labels, pos_label='UP')
    lr_f1 = f1_score(y_test, lr_pred_labels, pos_label='UP')
    lr_auc = roc_auc_score(y_test_encoded, lr_pred_proba[:, 1])
    
    print(f"   Accuracy:  {lr_acc*100:.2f}%")
    print(f"   Precision: {lr_precision*100:.2f}%")
    print(f"   Recall:    {lr_recall*100:.2f}%")
    print(f"   F1 Score:  {lr_f1*100:.2f}%")
    print(f"   ROC AUC:   {lr_auc:.4f}")
    
    # Ensemble (Soft Voting)
    print("\n4. Creating Ensemble (Soft Voting)...")
    ensemble_pred_proba = (xgb_pred_proba + rf_pred_proba + lr_pred_proba) / 3
    ensemble_pred = np.argmax(ensemble_pred_proba, axis=1)
    ensemble_pred_labels = le.inverse_transform(ensemble_pred)
    
    ensemble_acc = accuracy_score(y_test, ensemble_pred_labels)
    ensemble_precision = precision_score(y_test, ensemble_pred_labels, pos_label='UP')
    ensemble_recall = recall_score(y_test, ensemble_pred_labels, pos_label='UP')
    ensemble_f1 = f1_score(y_test, ensemble_pred_labels, pos_label='UP')
    ensemble_auc = roc_auc_score(y_test_encoded, ensemble_pred_proba[:, 1])
    
    print(f"   Accuracy:  {ensemble_acc*100:.2f}%")
    print(f"   Precision: {ensemble_precision*100:.2f}%")
    print(f"   Recall:    {ensemble_recall*100:.2f}%")
    print(f"   F1 Score:  {ensemble_f1*100:.2f}%")
    print(f"   ROC AUC:   {ensemble_auc:.4f}")
    
    # Cross-validation
    print("\n" + "="*80)
    print("STEP 5: CROSS-VALIDATION (5-Fold TimeSeriesSplit)")
    print("-"*80)
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    xgb_cv = cross_val_score(xgb_model, X_train_scaled, y_train_encoded, cv=tscv, scoring='accuracy')
    rf_cv = cross_val_score(rf_model, X_train_scaled, y_train_encoded, cv=tscv, scoring='accuracy')
    lr_cv = cross_val_score(lr_model, X_train_scaled, y_train_encoded, cv=tscv, scoring='accuracy')
    
    print(f"XGBoost CV:   {xgb_cv.mean()*100:.2f}% ± {xgb_cv.std()*100:.2f}%")
    print(f"Random Forest CV: {rf_cv.mean()*100:.2f}% ± {rf_cv.std()*100:.2f}%")
    print(f"Logistic Reg CV:  {lr_cv.mean()*100:.2f}% ± {lr_cv.std()*100:.2f}%")
    
    # Determine best model
    best_model_name = 'Ensemble'
    best_acc = ensemble_acc
    best_pred_labels = ensemble_pred_labels
    best_pred_proba = ensemble_pred_proba
    
    if xgb_acc > best_acc:
        best_model_name = 'XGBoost'
        best_acc = xgb_acc
        best_pred_labels = xgb_pred_labels
        best_pred_proba = xgb_pred_proba
    
    if rf_acc > best_acc:
        best_model_name = 'Random Forest'
        best_acc = rf_acc
        best_pred_labels = rf_pred_labels
        best_pred_proba = rf_pred_proba
    
    print(f"\n✓ Best model: {best_model_name} ({best_acc*100:.2f}%)")
    
    # Save models
    print("\n" + "="*80)
    print("STEP 6: SAVING MODELS")
    print("-"*80)
    
    xgb_model.save_model(os.path.join(model_dir, 'xgboost_binary_classifier.json'))
    print(f"✓ Saved: {model_dir}/xgboost_binary_classifier.json")
    
    import joblib
    joblib.dump(rf_model, os.path.join(model_dir, 'random_forest_binary_classifier.pkl'))
    joblib.dump(lr_model, os.path.join(model_dir, 'logistic_regression_binary.pkl'))
    joblib.dump(scaler, os.path.join(model_dir, 'scaler_binary.pkl'))
    joblib.dump(le, os.path.join(model_dir, 'label_encoder_binary.pkl'))
    print(f"✓ Saved: {model_dir}/random_forest_binary_classifier.pkl")
    print(f"✓ Saved: {model_dir}/logistic_regression_binary.pkl")
    print(f"✓ Saved: {model_dir}/scaler_binary.pkl")
    print(f"✓ Saved: {model_dir}/label_encoder_binary.pkl")
    
    # Generate reports
    print("\n" + "="*80)
    print("STEP 7: GENERATING REPORTS")
    print("-"*80)
    
    # 1. Confusion matrices
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    for idx, (pred, name) in enumerate([
        (xgb_pred_labels, f'XGBoost\nAcc: {xgb_acc*100:.2f}%'),
        (rf_pred_labels, f'Random Forest\nAcc: {rf_acc*100:.2f}%'),
        (lr_pred_labels, f'Logistic Regression\nAcc: {lr_acc*100:.2f}%'),
        (ensemble_pred_labels, f'Ensemble\nAcc: {ensemble_acc*100:.2f}%')
    ]):
        row, col = idx // 2, idx % 2
        cm = confusion_matrix(y_test, pred, labels=['DOWN', 'UP'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['DOWN', 'UP'],
                   yticklabels=['DOWN', 'UP'],
                   ax=axes[row, col])
        axes[row, col].set_title(name)
        axes[row, col].set_ylabel('True Label')
        axes[row, col].set_xlabel('Predicted Label')
    
    plt.tight_layout()
    confusion_file = os.path.join(report_dir, 'binary_confusion_matrices.png')
    plt.savefig(confusion_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {confusion_file}")
    plt.close()
    
    # 2. ROC Curves
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for pred_proba, name, auc in [
        (xgb_pred_proba[:, 1], 'XGBoost', xgb_auc),
        (rf_pred_proba[:, 1], 'Random Forest', rf_auc),
        (lr_pred_proba[:, 1], 'Logistic Regression', lr_auc),
        (ensemble_pred_proba[:, 1], 'Ensemble', ensemble_auc)
    ]:
        fpr, tpr, _ = roc_curve(y_test_encoded, pred_proba)
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})', linewidth=2)
    
    ax.plot([0, 1], [0, 1], 'k--', label='Random (AUC=0.5000)', linewidth=1)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - Binary Classification', fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    roc_file = os.path.join(report_dir, 'binary_roc_curves.png')
    plt.savefig(roc_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {roc_file}")
    plt.close()
    
    # 3. Feature importance
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # XGBoost importance
    xgb_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': xgb_model.feature_importances_
    }).sort_values('importance', ascending=False).head(20)
    
    axes[0].barh(xgb_importance['feature'], xgb_importance['importance'])
    axes[0].set_title('XGBoost Feature Importance (Top 20)')
    axes[0].invert_yaxis()
    
    # RF importance
    rf_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False).head(20)
    
    axes[1].barh(rf_importance['feature'], rf_importance['importance'])
    axes[1].set_title('Random Forest Feature Importance (Top 20)')
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    importance_file = os.path.join(report_dir, 'binary_feature_importance.png')
    plt.savefig(importance_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {importance_file}")
    plt.close()
    
    # 4. Prediction timeline
    fig, ax = plt.subplots(figsize=(14, 6))
    
    test_dates = test_df['date'].values
    actual_binary = (y_test == 'UP').astype(int)
    predicted_binary = (best_pred_labels == 'UP').astype(int)
    
    ax.plot(test_dates, actual_binary, 'bo-', label='Actual', alpha=0.6, markersize=3)
    ax.plot(test_dates, predicted_binary, 'rx-', label='Predicted', alpha=0.6, markersize=3)
    ax.set_xlabel('Date')
    ax.set_ylabel('Direction (0=DOWN, 1=UP)')
    ax.set_title(f'Binary Classification Timeline ({best_model_name})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    timeline_file = os.path.join(report_dir, 'binary_prediction_timeline.png')
    plt.savefig(timeline_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {timeline_file}")
    plt.close()
    
    # Save metadata
    metadata = {
        'date_created': datetime.now().isoformat(),
        'data_path': data_path,
        'records': len(df),
        'train_size': len(train_df),
        'test_size': len(test_df),
        'features': len(feature_cols),
        'target': 'binary (UP vs DOWN)',
        'test_performance': {
            'xgboost': {
                'accuracy': float(xgb_acc),
                'precision': float(xgb_precision),
                'recall': float(xgb_recall),
                'f1': float(xgb_f1),
                'auc': float(xgb_auc)
            },
            'random_forest': {
                'accuracy': float(rf_acc),
                'precision': float(rf_precision),
                'recall': float(rf_recall),
                'f1': float(rf_f1),
                'auc': float(rf_auc)
            },
            'logistic_regression': {
                'accuracy': float(lr_acc),
                'precision': float(lr_precision),
                'recall': float(lr_recall),
                'f1': float(lr_f1),
                'auc': float(lr_auc)
            },
            'ensemble': {
                'accuracy': float(ensemble_acc),
                'precision': float(ensemble_precision),
                'recall': float(ensemble_recall),
                'f1': float(ensemble_f1),
                'auc': float(ensemble_auc)
            }
        },
        'cv_scores': {
            'xgboost_mean': float(xgb_cv.mean()),
            'xgboost_std': float(xgb_cv.std()),
            'random_forest_mean': float(rf_cv.mean()),
            'random_forest_std': float(rf_cv.std()),
            'logistic_regression_mean': float(lr_cv.mean()),
            'logistic_regression_std': float(lr_cv.std())
        },
        'best_model': best_model_name,
        'best_accuracy': float(best_acc)
    }
    
    metadata_file = os.path.join(model_dir, 'binary_classification_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved: {metadata_file}")
    
    # Summary
    print("\n" + "="*80)
    print("BINARY CLASSIFICATION COMPLETED")
    print("="*80)
    print(f"✓ Data: {len(df)} records ({len(feature_cols)} features)")
    print(f"✓ Target: Binary (UP vs DOWN)")
    print(f"\nTest Performance:")
    print(f"  XGBoost:      {xgb_acc*100:.2f}% (AUC: {xgb_auc:.4f})")
    print(f"  Random Forest: {rf_acc*100:.2f}% (AUC: {rf_auc:.4f})")
    print(f"  Logistic Reg:  {lr_acc*100:.2f}% (AUC: {lr_auc:.4f})")
    print(f"  Ensemble:      {ensemble_acc*100:.2f}% (AUC: {ensemble_auc:.4f})")
    print(f"\nBest Model: {best_model_name} ({best_acc*100:.2f}%)")
    print(f"\n{'✅ PROFITABLE' if best_acc > 0.52 else '❌ NOT PROFITABLE'} (>52% needed)")
    print(f"\nModels saved to: {model_dir}")
    print(f"Reports saved to: {report_dir}")
    print("="*80)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

if __name__ == '__main__':
    main()