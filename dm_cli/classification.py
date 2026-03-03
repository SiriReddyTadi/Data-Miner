"""
Classification
===============
- Build features from numeric columns
- Decision Tree, Naive Bayes, SVM classifiers
- Ensemble methods: Bagging, Boosting, Random Forest
- SMOTE for class imbalance
- F1-score, AUC-ROC evaluation
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dm_cli.utils import show_image, show_csv

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (f1_score, roc_auc_score, precision_score,
                             recall_score, accuracy_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


# ── Feature Preparation ──────────────────────────────────────

def prepare_features(df, config):
    """
    Create feature matrix and labels for classification.
    Features: rolling stats, percentage changes from numeric columns.
    Label: auto-generated (next value goes up=1, down=0) or user-specified target.
    """
    print("\nPreparing features for classification...")

    group_col = config.get('group_col')
    numeric_cols = config.get('numeric_cols', [])
    target_col = config.get('target_col')

    feature_df = df.copy()
    feature_cols = []

    # Generate features from each numeric column
    for col in numeric_cols:
        if col not in feature_df.columns:
            continue

        # Percentage change
        pct_col = f'{col}_PctChange'
        if group_col and group_col in feature_df.columns:
            feature_df[pct_col] = feature_df.groupby(group_col)[col].pct_change()
        else:
            feature_df[pct_col] = feature_df[col].pct_change()
        feature_cols.append(pct_col)

        # Rolling mean (5-window)
        ma_col = f'{col}_MA5'
        if group_col and group_col in feature_df.columns:
            feature_df[ma_col] = feature_df.groupby(group_col)[col].transform(
                lambda x: x.rolling(5, min_periods=1).mean()
            )
        else:
            feature_df[ma_col] = feature_df[col].rolling(5, min_periods=1).mean()
        feature_cols.append(ma_col)

        # Rolling std (5-window)
        std_col = f'{col}_Std5'
        if group_col and group_col in feature_df.columns:
            feature_df[std_col] = feature_df.groupby(group_col)[col].transform(
                lambda x: x.rolling(5, min_periods=1).std()
            )
        else:
            feature_df[std_col] = feature_df[col].rolling(5, min_periods=1).std()
        feature_cols.append(std_col)

    # Label generation
    if target_col and target_col in feature_df.columns:
        # Use first numeric col to predict if target goes up
        primary = numeric_cols[0] if numeric_cols else target_col
        if group_col and group_col in feature_df.columns:
            feature_df['Next_Val'] = feature_df.groupby(group_col)[primary].shift(-1)
        else:
            feature_df['Next_Val'] = feature_df[primary].shift(-1)
        feature_df['Label'] = (feature_df['Next_Val'] > feature_df[primary]).astype(int)
    else:
        # Default: predict if first numeric col goes up next period
        primary = numeric_cols[0] if numeric_cols else None
        if primary and primary in feature_df.columns:
            if group_col and group_col in feature_df.columns:
                feature_df['Next_Val'] = feature_df.groupby(group_col)[primary].shift(-1)
            else:
                feature_df['Next_Val'] = feature_df[primary].shift(-1)
            feature_df['Label'] = (feature_df['Next_Val'] > feature_df[primary]).astype(int)
        else:
            print("  Cannot generate labels. No numeric columns available.")
            return None, None, []

    # Drop NaN rows
    feature_df = feature_df.dropna(subset=feature_cols + ['Label'])

    X = feature_df[feature_cols].values
    y = feature_df['Label'].values

    # Replace inf with 0
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"  Features shape: {X.shape}")
    print(f"  Label distribution: Up={np.sum(y==1)}, Down={np.sum(y==0)}")

    return X, y, feature_cols


# ── SMOTE for Class Imbalance ─────────────────────────────────

def apply_smote(X_train, y_train):
    """Apply SMOTE to handle class imbalance. Skips if only one class."""
    unique_classes = np.unique(y_train)
    if len(unique_classes) < 2:
        print("\n  SMOTE skipped — only one class present in training data")
        return X_train, y_train

    min_class_count = min(np.sum(y_train == c) for c in unique_classes)
    if min_class_count < 2:
        print("\n  SMOTE skipped — minority class has too few samples")
        return X_train, y_train

    print("\nApplying SMOTE for class balancing...")
    try:
        smote = SMOTE(random_state=42, k_neighbors=min(5, min_class_count - 1))
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        print(f"  Before: {len(y_train)} samples")
        print(f"  After:  {len(y_resampled)} samples")
        print(f"  Class 0: {np.sum(y_resampled==0)}, Class 1: {np.sum(y_resampled==1)}")
        return X_resampled, y_resampled
    except Exception as e:
        print(f"\n  SMOTE failed ({e}), proceeding without balancing")
        return X_train, y_train


# ── Classifiers ───────────────────────────────────────────────

def train_classifiers(X_train, y_train):
    """Train all classifiers and return them as a dictionary."""
    print("\nTraining classifiers...")

    models = {
        'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
        'Naive Bayes': GaussianNB(),
        'SVM (Linear)': SVC(kernel='linear', C=100, probability=True, random_state=42, max_iter=5000),
        'Bagging': BaggingClassifier(n_estimators=50, random_state=42),
        'AdaBoost': AdaBoostClassifier(n_estimators=50, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42),
    }

    trained = {}
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model

    return trained


# ── Evaluation ────────────────────────────────────────────────

def evaluate_all(models, X_test, y_test):
    """Evaluate all classifiers and return results table."""
    print("\n===== Classifier Performance Comparison =====")

    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)

        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)
        except:
            auc = 0.0

        result = {
            'Classifier': name,
            'Accuracy': round(accuracy_score(y_test, y_pred), 4),
            'Precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
            'Recall': round(recall_score(y_test, y_pred, zero_division=0), 4),
            'F1-Score': round(f1_score(y_test, y_pred, zero_division=0), 4),
            'AUC-ROC': round(auc, 4),
        }
        results.append(result)

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    return results_df


def plot_roc_curves(models, X_test, y_test, output_dir):
    """Plot ROC curves for all classifiers."""
    plt.figure(figsize=(10, 7))

    for name, model in models.items():
        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', linewidth=2)
        except:
            pass

    plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves: All Classifiers', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fpath = os.path.join(output_dir, 'roc_curves.png')
    plt.savefig(fpath, dpi=150)
    plt.close()
    show_image(fpath)
    print("ROC curves saved and opened")


# ── Main ──────────────────────────────────────────────────────

def run_classification(df, output_dir, config):
    """Run all classification tasks."""
    print("\n" + "="*60)
    print("  CLASSIFICATION")
    print("="*60)

    # Prepare features
    X, y, feature_names = prepare_features(df, config)
    if X is None:
        return {}, pd.DataFrame()

    # Guard: too few samples
    if len(X) < 10:
        print("\n  ⚠ Too few samples for classification (need at least 10). Skipping.")
        return {}, pd.DataFrame()

    # Guard: single class
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print(f"\n  ⚠ Only one class found (label={unique_classes[0]}). Cannot classify. Skipping.")
        return {}, pd.DataFrame()

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split (use stratify only if both classes have enough samples)
    min_class = min(np.sum(y == c) for c in unique_classes)
    try:
        if min_class >= 2:
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.3, random_state=42, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.3, random_state=42
            )
    except ValueError as e:
        print(f"\n  ⚠ Cannot split data: {e}. Skipping classification.")
        return {}, pd.DataFrame()

    # Apply SMOTE on training set
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    # Train classifiers
    models = train_classifiers(X_train_sm, y_train_sm)

    # Evaluate
    results_df = evaluate_all(models, X_test, y_test)

    # Save results
    csv_path = os.path.join(output_dir, 'classifier_comparison.csv')
    results_df.to_csv(csv_path, index=False)
    show_csv(results_df, 'Classifier Comparison')

    # Plot ROC curves
    plot_roc_curves(models, X_test, y_test, output_dir)

    return models, results_df
