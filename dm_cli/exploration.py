"""
Data Exploration & Dissimilarity Measures
==========================================
- Load and inspect any CSV dataset
- Compute basic statistics per group
- Plot histograms for numeric columns
- Jaccard and Euclidean dissimilarity (from scratch)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from dm_cli.utils import show_image


# ── Data Loading ──────────────────────────────────────────────

def load_data(filepath, config):
    """Load CSV, parse dates if available, sort by group and date."""
    date_col = config.get('date_col')
    parse = [date_col] if date_col else None
    try:
        df = pd.read_csv(filepath, parse_dates=parse)
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, parse_dates=parse, encoding='latin-1')

    group_col = config.get('group_col')
    if group_col and date_col and group_col in df.columns and date_col in df.columns:
        df.sort_values([group_col, date_col], inplace=True)
    elif date_col and date_col in df.columns:
        df.sort_values(date_col, inplace=True)

    df.reset_index(drop=True, inplace=True)

    group_msg = f", {df[group_col].nunique()} groups" if group_col else ""
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns{group_msg}")
    if date_col and date_col in df.columns:
        print(f"Date range: {df[date_col].min()} to {df[date_col].max()}")
    return df


# ── Basic Statistics ──────────────────────────────────────────

def compute_basic_stats(df, config):
    """Compute mean, variance, std, min, max, skewness per group for numeric columns."""
    group_col = config.get('group_col')
    numeric_cols = config.get('numeric_cols', [])

    if not numeric_cols:
        print("  No numeric columns selected for statistics.")
        return None

    agg_dict = {}
    for col in numeric_cols:
        if col in df.columns:
            agg_dict[f'{col}_Mean'] = (col, 'mean')
            agg_dict[f'{col}_Var'] = (col, 'var')
            agg_dict[f'{col}_Std'] = (col, 'std')
            agg_dict[f'{col}_Min'] = (col, 'min')
            agg_dict[f'{col}_Max'] = (col, 'max')
            agg_dict[f'{col}_Skew'] = (col, 'skew')

    if group_col and group_col in df.columns:
        stats = df.groupby(group_col).agg(**agg_dict).round(2)
    else:
        # No grouping — compute overall stats
        stats_data = {}
        for col in numeric_cols:
            if col in df.columns:
                stats_data[f'{col}_Mean'] = df[col].mean()
                stats_data[f'{col}_Var'] = df[col].var()
                stats_data[f'{col}_Std'] = df[col].std()
                stats_data[f'{col}_Min'] = df[col].min()
                stats_data[f'{col}_Max'] = df[col].max()
                stats_data[f'{col}_Skew'] = df[col].skew()
        stats = pd.DataFrame([stats_data]).round(2)

    print(f"\n===== Basic Statistics =====")
    print(stats.to_string())
    return stats


# ── Histograms ────────────────────────────────────────────────

def plot_histograms(df, output_dir, config):
    """Plot histograms for selected numeric columns, grouped if applicable."""
    group_col = config.get('group_col')
    numeric_cols = config.get('numeric_cols', [])

    for col in numeric_cols:
        if col not in df.columns:
            continue

        if group_col and group_col in df.columns:
            top_groups = df[group_col].value_counts().head(6).index.tolist()
            n = len(top_groups)
            if n == 0:
                continue
            rows = (n + 2) // 3
            fig, axes = plt.subplots(rows, 3, figsize=(15, 4 * rows))
            if rows == 1:
                axes = np.array([axes])  # ensure 2D for flatten()
            fig.suptitle(f'{col} Distribution (Top {n} groups)', fontsize=14)
            for ax, grp in zip(axes.flatten()[:n], top_groups):
                data = df[df[group_col] == grp][col].dropna()
                ax.hist(data, bins=40, color='steelblue', edgecolor='white', alpha=0.8)
                ax.set_title(str(grp), fontsize=10)
                ax.set_xlabel(col)
                ax.set_ylabel('Frequency')
            # Hide empty axes
            for ax in axes.flatten()[n:]:
                ax.set_visible(False)
        else:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.hist(df[col].dropna(), bins=40, color='steelblue', edgecolor='white', alpha=0.8)
            ax.set_title(f'{col} Distribution', fontsize=14)
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')

        plt.tight_layout()
        fname = f'histograms_{col.lower().replace(" ", "_")}.png'
        fpath = os.path.join(output_dir, fname)
        plt.savefig(fpath, dpi=150)
        plt.close()
        show_image(fpath)

    print("Histograms saved and opened")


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


def compute_dissimilarity_matrix(df, output_dir, config):
    """
    Build feature vectors per group, then compute pairwise
    Jaccard and Euclidean dissimilarity.
    """
    group_col = config.get('group_col')
    numeric_cols = config.get('numeric_cols', [])

    if not group_col or group_col not in df.columns:
        print("  Dissimilarity requires a group-by column. Skipping.")
        return None, None

    # Build feature vectors per group (mean and std of each numeric col)
    agg_dict = {}
    for col in numeric_cols:
        if col in df.columns:
            agg_dict[f'mean_{col}'] = (col, 'mean')
            agg_dict[f'std_{col}'] = (col, 'std')

    group_features = df.groupby(group_col).agg(**agg_dict).dropna()
    groups = group_features.index.tolist()
    n = len(groups)
    features = group_features.values

    # Normalize for Jaccard (binarize at median)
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

    # Plot heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    sns.heatmap(euclidean_matrix, xticklabels=groups, yticklabels=groups,
                cmap='YlOrRd', ax=axes[0], fmt='.0f')
    axes[0].set_title('Euclidean Dissimilarity')
    axes[0].tick_params(axis='both', labelsize=7)

    sns.heatmap(jaccard_matrix, xticklabels=groups, yticklabels=groups,
                cmap='Blues', ax=axes[1], annot=False)
    axes[1].set_title('Jaccard Dissimilarity')
    axes[1].tick_params(axis='both', labelsize=7)

    plt.tight_layout()
    fpath = os.path.join(output_dir, 'dissimilarity_heatmaps.png')
    plt.savefig(fpath, dpi=150)
    plt.close()
    show_image(fpath)
    print("Dissimilarity heatmaps saved and opened")

    return euclidean_matrix, jaccard_matrix


# ── Main ──────────────────────────────────────────────────────

def run_exploration(data_path, output_dir, config):
    """Run all exploration tasks."""
    print("\n" + "="*60)
    print("  DATA EXPLORATION & DISSIMILARITY")
    print("="*60)

    df = load_data(data_path, config)
    stats = compute_basic_stats(df, config)
    plot_histograms(df, output_dir, config)
    euclidean_mat, jaccard_mat = compute_dissimilarity_matrix(df, output_dir, config)

    return df, stats
