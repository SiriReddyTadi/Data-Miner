"""
Classification
===============
- Build features from pattern occurrences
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

def prepare_features(df):
    """
    Create feature matrix and labels for classification.
    Features: price stats, volume, price change, etc.
    Label: profitable (1) if next-day close > today's close, else loss (0).
    """
    print("\nPreparing features for classification...")

    feature_df = df.copy()

    # Compute price change and volatility features
    feature_df['Price_Change'] = feature_df.groupby('Symbol')['Close'].pct_change()
    feature_df['Volatility'] = feature_df['High'] - feature_df['Low']
    feature_df['Range_Pct'] = feature_df['Volatility'] / feature_df['Close']
    feature_df['Volume_Change'] = feature_df.groupby('Symbol')['Volume'].pct_change()
    feature_df['Close_Prev_Ratio'] = feature_df['Close'] / feature_df['Prev Close']

    # Rolling features (5-day window)
    for col in ['Close', 'Volume']:
        feature_df[f'{col}_MA5'] = feature_df.groupby('Symbol')[col].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )
        feature_df[f'{col}_Std5'] = feature_df.groupby('Symbol')[col].transform(
            lambda x: x.rolling(5, min_periods=1).std()
        )

    # Label: next-day return (profitable = 1, loss = 0)
    feature_df['Next_Close'] = feature_df.groupby('Symbol')['Close'].shift(-1)
    feature_df['Label'] = (feature_df['Next_Close'] > feature_df['Close']).astype(int)

    # Drop rows with NaN
    feature_cols = ['Price_Change', 'Volatility', 'Range_Pct', 'Volume_Change',
                    'Close_Prev_Ratio', 'Close_MA5', 'Volume_MA5',
                    'Close_Std5', 'Volume_Std5']
    feature_df = feature_df.dropna(subset=feature_cols + ['Label'])

    X = feature_df[feature_cols].values
    y = feature_df['Label'].values

    # Replace inf with 0
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"  Features shape: {X.shape}")
    print(f"  Label distribution: Profitable={np.sum(y==1)}, Loss={np.sum(y==0)}")

    return X, y, feature_cols


# ── SMOTE for Class Imbalance ─────────────────────────────────

def apply_smote(X_train, y_train):
    """Apply SMOTE to handle class imbalance."""
    print("\nApplying SMOTE for class balancing...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print(f"  Before: {len(y_train)} samples")
    print(f"  After:  {len(y_resampled)} samples")
    print(f"  Class 0: {np.sum(y_resampled==0)}, Class 1: {np.sum(y_resampled==1)}")
    return X_resampled, y_resampled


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

        # AUC-ROC (requires probability estimates)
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
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=150)
    plt.close()
    print("\nSaved ROC curves to outputs/")


# ── Main ──────────────────────────────────────────────────────

def run_classification(df, output_dir):
    """Run all classification tasks."""
    print("\n" + "="*60)
    print("  CLASSIFICATION")
    print("="*60)

    # Prepare features
    X, y, feature_names = prepare_features(df)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42, stratify=y
    )

    # Apply SMOTE on training set
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    # Train classifiers
    models = train_classifiers(X_train_sm, y_train_sm)

    # Evaluate
    results_df = evaluate_all(models, X_test, y_test)

    # Save results
    results_df.to_csv(os.path.join(output_dir, 'classifier_comparison.csv'), index=False)

    # Plot ROC curves
    plot_roc_curves(models, X_test, y_test, output_dir)

    return models, results_df


if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)
    df = pd.read_csv('data/NIFTY50_all.csv', parse_dates=['Date'])
    run_classification(df, 'outputs')
