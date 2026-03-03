"""
Data Exploration & Dissimilarity Measures
==========================================
- Load NSE Nifty50 data
- Compute basic statistics per stock
- Plot histograms for price and volume
- Jaccard and Euclidean dissimilarity (from scratch)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


# ── Data Loading ──────────────────────────────────────────────

def load_data(filepath):
    """Load CSV, parse dates, sort by Date and Symbol."""
    df = pd.read_csv(filepath, parse_dates=['Date'])
    df.sort_values(['Symbol', 'Date'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Loaded {len(df)} rows, {df['Symbol'].nunique()} stocks")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    return df


# ── Basic Statistics ──────────────────────────────────────────

def compute_basic_stats(df):
    """Compute mean, variance, std, min, max, skewness per stock for Close and Volume."""
    stats = df.groupby('Symbol').agg(
        Close_Mean=('Close', 'mean'),
        Close_Var=('Close', 'var'),
        Close_Std=('Close', 'std'),
        Close_Min=('Close', 'min'),
        Close_Max=('Close', 'max'),
        Close_Skew=('Close', 'skew'),
        Volume_Mean=('Volume', 'mean'),
        Volume_Var=('Volume', 'var'),
        Volume_Std=('Volume', 'std'),
        Volume_Min=('Volume', 'min'),
        Volume_Max=('Volume', 'max'),
        Volume_Skew=('Volume', 'skew'),
    ).round(2)

    print("\n===== Basic Statistics Per Stock =====")
    print(stats.to_string())
    return stats


# ── Histograms ────────────────────────────────────────────────

def plot_histograms(df, output_dir):
    """Plot Close price and Volume histograms for top 6 stocks by row count."""
    top_stocks = df['Symbol'].value_counts().head(6).index.tolist()

    # Close price histograms
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Close Price Distribution (Top 6 Stocks)', fontsize=14)
    for ax, stock in zip(axes.flatten(), top_stocks):
        data = df[df['Symbol'] == stock]['Close'].dropna()
        ax.hist(data, bins=40, color='steelblue', edgecolor='white', alpha=0.8)
        ax.set_title(stock, fontsize=10)
        ax.set_xlabel('Close Price')
        ax.set_ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'histograms_close_price.png'), dpi=150)
    plt.close()

    # Volume histograms
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Volume Distribution (Top 6 Stocks)', fontsize=14)
    for ax, stock in zip(axes.flatten(), top_stocks):
        data = df[df['Symbol'] == stock]['Volume'].dropna()
        ax.hist(data, bins=40, color='coral', edgecolor='white', alpha=0.8)
        ax.set_title(stock, fontsize=10)
        ax.set_xlabel('Volume')
        ax.set_ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'histograms_volume.png'), dpi=150)
    plt.close()
    print("Saved histograms to outputs/")


# ── Dissimilarity Measures (from scratch) ─────────────────────

def jaccard_dissimilarity(vec1, vec2):
    """
    Compute Jaccard dissimilarity between two binary vectors.
    J_dissimilarity = 1 - |intersection| / |union|
    """
    set1 = set(np.where(vec1 > 0)[0])
    set2 = set(np.where(vec2 > 0)[0])
    if len(set1 | set2) == 0:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return 1.0 - (intersection / union)


def euclidean_dissimilarity(vec1, vec2):
    """Compute Euclidean distance from scratch (no scipy)."""
    diff = vec1 - vec2
    return np.sqrt(np.sum(diff ** 2))


def compute_dissimilarity_matrix(df, output_dir):
    """
    Build feature vectors per stock (mean Close, mean Volume, std Close, std Volume),
    then compute pairwise Jaccard and Euclidean dissimilarity.
    """
    # Build feature vectors per stock
    stock_features = df.groupby('Symbol').agg(
        mean_close=('Close', 'mean'),
        std_close=('Close', 'std'),
        mean_volume=('Volume', 'mean'),
        std_volume=('Volume', 'std'),
    ).dropna()

    stocks = stock_features.index.tolist()
    n = len(stocks)
    features = stock_features.values

    # Normalize features to [0, 1] for Jaccard (binarize at median)
    medians = np.median(features, axis=0)
    binary_features = (features > medians).astype(int)

    # Euclidean dissimilarity matrix
    euclidean_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            euclidean_matrix[i][j] = euclidean_dissimilarity(features[i], features[j])

    # Jaccard dissimilarity matrix
    jaccard_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            jaccard_matrix[i][j] = jaccard_dissimilarity(binary_features[i], binary_features[j])

    # Plot Euclidean heatmap
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    sns.heatmap(euclidean_matrix, xticklabels=stocks, yticklabels=stocks,
                cmap='YlOrRd', ax=axes[0], fmt='.0f')
    axes[0].set_title('Euclidean Dissimilarity Between Stocks')
    axes[0].tick_params(axis='both', labelsize=7)

    sns.heatmap(jaccard_matrix, xticklabels=stocks, yticklabels=stocks,
                cmap='Blues', ax=axes[1], annot=False)
    axes[1].set_title('Jaccard Dissimilarity Between Stocks')
    axes[1].tick_params(axis='both', labelsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dissimilarity_heatmaps.png'), dpi=150)
    plt.close()
    print("Saved dissimilarity heatmaps to outputs/")

    return euclidean_matrix, jaccard_matrix


# ── Main ──────────────────────────────────────────────────────

def run_exploration(data_path, output_dir):
    """Run all exploration tasks."""
    print("\n" + "="*60)
    print("  DATA EXPLORATION & DISSIMILARITY")
    print("="*60)

    df = load_data(data_path)
    stats = compute_basic_stats(df)
    plot_histograms(df, output_dir)
    euclidean_mat, jaccard_mat = compute_dissimilarity_matrix(df, output_dir)

    return df, stats


if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)
    data_path = os.path.join('data', 'NIFTY50_all.csv')
    run_exploration(data_path, 'outputs')
