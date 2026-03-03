"""
Clustering & Outlier Detection
================================
- K-Means, Hierarchical (Agglomerative), DBSCAN clustering
- Silhouette score, Davies-Bouldin validation
- Grubbs' test (from scratch) and LOF for outlier detection
- t-SNE and PCA visualizations
- Top-5 anomalous records report
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import LocalOutlierFactor
from scipy import stats as scipy_stats
from scipy.cluster.hierarchy import dendrogram, linkage


# ── Create Feature Embeddings ─────────────────────────────────

def create_pattern_embeddings(df, config):
    """
    Build numerical feature vectors for each row.
    Features: selected numeric columns, standardized.
    """
    print("\nCreating pattern embeddings...")
    numeric_cols = config.get('numeric_cols', [])
    group_col = config.get('group_col')
    all_numeric = config.get('all_numeric', numeric_cols)

    # Use all available numeric columns for embeddings
    embed_cols = [c for c in all_numeric if c in df.columns]
    if not embed_cols:
        embed_cols = [c for c in numeric_cols if c in df.columns]

    if not embed_cols:
        print("  No numeric columns for embeddings.")
        return None, None, []

    embed_df = df[embed_cols].copy()

    # Add derived features if we have group column
    if group_col and group_col in df.columns:
        for col in numeric_cols[:2]:  # First 2 numeric cols
            if col in df.columns:
                pct = f'{col}_pct'
                embed_df[pct] = df.groupby(group_col)[col].pct_change().fillna(0)
                embed_cols.append(pct)

    embed_df = embed_df.fillna(0)
    embed_df = embed_df.replace([np.inf, -np.inf], 0)

    scaler = StandardScaler()
    X = scaler.fit_transform(embed_df)

    print(f"  Embedding shape: {X.shape}")
    return X, embed_df, embed_cols


# ── K-Means Clustering ───────────────────────────────────────

def kmeans_clustering(X, k=5):
    """Run K-Means clustering."""
    print(f"\nRunning K-Means (k={k})...")
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    unique, counts = np.unique(labels, return_counts=True)
    print(f"  Cluster sizes: {dict(zip(unique, counts))}")
    return labels, model


# ── Hierarchical Clustering ──────────────────────────────────

def hierarchical_clustering(X, n_clusters=5, output_dir=None):
    """Run Agglomerative clustering on a sample (full data may be too large)."""
    print(f"\nRunning Hierarchical Clustering (n_clusters={n_clusters})...")
    sample_size = min(10000, len(X))
    np.random.seed(42)
    sample_idx = np.random.choice(len(X), sample_size, replace=False)
    X_sample = X[sample_idx]

    model = AgglomerativeClustering(n_clusters=n_clusters)
    labels = model.fit_predict(X_sample)
    print(f"  Clustered {sample_size} samples")
    unique, counts = np.unique(labels, return_counts=True)
    print(f"  Cluster sizes: {dict(zip(unique, counts))}")

    # Dendrogram (on smaller sample)
    if output_dir:
        dendro_size = min(500, len(X_sample))
        Z = linkage(X_sample[:dendro_size], method='ward')
        plt.figure(figsize=(12, 6))
        dendrogram(Z, truncate_mode='lastp', p=30, no_labels=True)
        plt.title('Hierarchical Clustering Dendrogram')
        plt.xlabel('Cluster')
        plt.ylabel('Distance')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'dendrogram.png'), dpi=150)
        plt.close()

    return labels, sample_idx


# ── DBSCAN Clustering ────────────────────────────────────────

def dbscan_clustering(X, sample_idx, eps=0.8, min_samples=10):
    """Run DBSCAN clustering on sampled data."""
    print(f"\nRunning DBSCAN (eps={eps}, min_samples={min_samples})...")
    X_sample = X[sample_idx]
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X_sample)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    print(f"  Found {n_clusters} clusters, {n_noise} noise points")
    return labels


# ── Cluster Validation ───────────────────────────────────────

def validate_clusters(X, labels_dict, sample_idx=None):
    """Compute Silhouette score and Davies-Bouldin index for each clustering."""
    print("\n===== Cluster Validation =====")
    results = []

    for method, labels in labels_dict.items():
        n_unique = len(set(labels)) - (1 if -1 in labels else 0)
        if n_unique < 2:
            print(f"  {method}: Not enough clusters for validation")
            continue

        if method == 'K-Means':
            val_size = min(10000, len(X))
            np.random.seed(42)
            val_idx = np.random.choice(len(X), val_size, replace=False)
            X_val = X[val_idx]
            labels_val = labels[val_idx]
        else:
            if sample_idx is not None:
                X_val = X[sample_idx[:len(labels)]]
                labels_val = labels
            else:
                X_val = X[:len(labels)]
                labels_val = labels

        try:
            sil = silhouette_score(X_val, labels_val, sample_size=min(5000, len(X_val)))
            db = davies_bouldin_score(X_val, labels_val)
            print(f"  {method}: Silhouette={sil:.4f}, Davies-Bouldin={db:.4f}")
            results.append({'Method': method, 'Silhouette': sil, 'Davies-Bouldin': db})
        except Exception as e:
            print(f"  {method}: Validation failed ({e})")

    return pd.DataFrame(results)


# ── Grubbs' Test (from scratch) ──────────────────────────────

def grubbs_test(data, alpha=0.05):
    """
    Grubbs' test for detecting outliers (implemented from scratch).
    Returns indices of detected outliers.
    """
    data = np.array(data, dtype=float)
    outlier_indices = []

    while len(data) > 2:
        n = len(data)
        mean = np.mean(data)
        std = np.std(data, ddof=1)
        if std == 0:
            break

        # Find the value furthest from the mean
        abs_diff = np.abs(data - mean)
        max_idx = np.argmax(abs_diff)
        G = abs_diff[max_idx] / std

        # Critical value from t-distribution
        t_val = scipy_stats.t.ppf(1 - alpha / (2 * n), n - 2)
        G_critical = ((n - 1) / np.sqrt(n)) * np.sqrt(t_val**2 / (n - 2 + t_val**2))

        if G > G_critical:
            outlier_indices.append(max_idx)
            data = np.delete(data, max_idx)
        else:
            break

    return outlier_indices


def detect_outliers_grubbs(X):
    """Apply Grubbs' test on each feature dimension."""
    print("\nRunning Grubbs' test for statistical outlier detection...")
    all_outliers = set()
    for col_idx in range(X.shape[1]):
        outliers = grubbs_test(X[:, col_idx])
        all_outliers.update(outliers)
    print(f"  Grubbs' test detected {len(all_outliers)} outlier indices")
    return list(all_outliers)


# ── LOF Outlier Detection ────────────────────────────────────

def lof_detection(X, n_neighbors=20):
    """Detect outliers using Local Outlier Factor on sampled data."""
    sample_size = min(10000, len(X))
    # Ensure n_neighbors < sample_size
    actual_neighbors = min(n_neighbors, sample_size - 1)
    if actual_neighbors < 2:
        print("\n  LOF skipped — too few samples")
        return np.ones(sample_size), np.zeros(sample_size), np.arange(sample_size)

    print(f"\nRunning LOF (n_neighbors={actual_neighbors})...")
    np.random.seed(42)
    lof_idx = np.random.choice(len(X), sample_size, replace=False)
    X_sample = X[lof_idx]

    lof = LocalOutlierFactor(n_neighbors=actual_neighbors)
    labels = lof.fit_predict(X_sample)
    scores = -lof.negative_outlier_factor_

    n_outliers = np.sum(labels == -1)
    print(f"  LOF detected {n_outliers} outliers (from {sample_size} samples)")
    return labels, scores, lof_idx


# ── Visualizations ────────────────────────────────────────────

def visualize_clusters(X, labels, output_dir, method_name='KMeans', sample_idx=None):
    """Create t-SNE and PCA cluster visualizations."""
    print(f"\nVisualizing clusters ({method_name})...")

    if sample_idx is not None:
        X_viz = X[sample_idx[:len(labels)]]
    else:
        X_viz = X[:len(labels)]

    n_features = X_viz.shape[1] if len(X_viz.shape) > 1 else 1
    if n_features < 2:
        print(f"  Skipping visualization — need at least 2 features (have {n_features})")
        return

    # Sample for speed
    max_viz = min(3000, len(X_viz))
    np.random.seed(42)
    viz_idx = np.random.choice(len(X_viz), max_viz, replace=False)

    try:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # PCA
        n_comp = min(2, n_features)
        pca = PCA(n_components=n_comp)
        X_pca = pca.fit_transform(X_viz[viz_idx])
        if n_comp == 2:
            axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels[viz_idx],
                            cmap='tab10', alpha=0.5, s=10)
        else:
            axes[0].scatter(X_pca[:, 0], np.zeros(len(X_pca)), c=labels[viz_idx],
                            cmap='tab10', alpha=0.5, s=10)
        axes[0].set_title(f'{method_name} — PCA')
        axes[0].set_xlabel('PC1')
        axes[0].set_ylabel('PC2')

        # t-SNE (dynamic perplexity)
        perp = min(30, max(5, len(X_viz[viz_idx]) - 1))
        tsne = TSNE(n_components=2, random_state=42, perplexity=perp)
        X_tsne = tsne.fit_transform(X_viz[viz_idx])
        axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels[viz_idx],
                        cmap='tab10', alpha=0.5, s=10)
        axes[1].set_title(f'{method_name} — t-SNE')

        plt.tight_layout()
        fname = f'clusters_{method_name.lower().replace(" ", "_")}.png'
        plt.savefig(os.path.join(output_dir, fname), dpi=150)
        plt.close()
        print(f"  Saved cluster visualization for {method_name}")
    except Exception as e:
        plt.close('all')
        print(f"  Visualization failed for {method_name}: {e}")


def outlier_report(embed_df, lof_labels, lof_scores, grubbs_outliers, lof_idx,
                   output_dir, config, df=None):
    """Generate Top-5 anomalous records report."""
    group_col = config.get('group_col')
    date_col = config.get('date_col')
    numeric_cols = config.get('numeric_cols', [])

    outlier_mask = lof_labels == -1
    outlier_indices = lof_idx[outlier_mask]
    outlier_scores = lof_scores[outlier_mask]
    top5_idx = outlier_indices[np.argsort(outlier_scores)[-5:][::-1]]
    top5_scores = np.sort(outlier_scores)[-5:][::-1]

    print(f"\n===== OUTLIER REPORT: Top-5 Anomalous Records =====\n")
    report_data = []
    for rank, (idx, score) in enumerate(zip(top5_idx, top5_scores), 1):
        row_info = {}
        label_parts = []

        if df is not None and idx < len(df):
            row = df.iloc[idx]
            if group_col and group_col in df.columns:
                label_parts.append(f"{row[group_col]}")
                row_info['Group'] = row[group_col]
            if date_col and date_col in df.columns:
                label_parts.append(f"on {row[date_col]}")
                row_info['Date'] = str(row[date_col])
            for col in numeric_cols[:2]:
                if col in df.columns:
                    row_info[col] = row[col]

        label = ' '.join(label_parts) if label_parts else f"Row {idx}"
        print(f"  #{rank}: {label}")
        for k, v in row_info.items():
            if k not in ('Group', 'Date'):
                print(f"     {k}={v}")
        print(f"     LOF Score={score:.4f}")

        row_info['LOF_Score'] = round(score, 4)
        report_data.append(row_info)

    report_df = pd.DataFrame(report_data)
    report_df.to_csv(os.path.join(output_dir, 'outlier_report.csv'), index=False)
    print(f"\nSaved outlier report to outputs/")
    return report_df


# ── Main ──────────────────────────────────────────────────────

def run_clustering(df, output_dir, config):
    """Run all clustering tasks."""
    print("\n" + "="*60)
    print("  CLUSTERING & OUTLIER DETECTION")
    print("="*60)

    # Create embeddings
    X, embed_df, embed_cols = create_pattern_embeddings(df, config)
    if X is None:
        return None, pd.DataFrame(), pd.DataFrame()

    # K-Means
    kmeans_labels, kmeans_model = kmeans_clustering(X, 5)

    # Hierarchical
    hier_labels, sample_idx = hierarchical_clustering(X, 5, output_dir)

    # DBSCAN
    dbscan_labels = dbscan_clustering(X, sample_idx, 0.8, 10)

    # Validation
    labels_dict = {
        'K-Means': kmeans_labels,
        'Hierarchical': hier_labels,
        'DBSCAN': dbscan_labels,
    }
    validation_df = validate_clusters(X, labels_dict, sample_idx)

    # Grubbs' test
    grubbs_outliers = detect_outliers_grubbs(X[sample_idx])

    # LOF
    lof_labels, lof_scores, lof_idx = lof_detection(X, 20)

    # Visualizations
    visualize_clusters(X, kmeans_labels, output_dir, 'KMeans')
    visualize_clusters(X, hier_labels, output_dir, 'Hierarchical', sample_idx)

    # Outlier report
    report_df = outlier_report(embed_df, lof_labels, lof_scores, grubbs_outliers,
                               lof_idx, output_dir, config, df)

    # Save validation
    validation_df.to_csv(os.path.join(output_dir, 'cluster_validation.csv'), index=False)
    print(f"\nSaved cluster validation to outputs/")

    return kmeans_labels, validation_df, report_df
