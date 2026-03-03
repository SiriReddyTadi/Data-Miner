"""
Clustering & Outlier Detection
================================
- K-Means, Hierarchical (Agglomerative), DBSCAN clustering
- Silhouette score, Davies-Bouldin validation
- Grubbs' test (from scratch) and LOF for outlier detection
- t-SNE and PCA visualizations
- Top-5 anomalous trading sequences report
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import LocalOutlierFactor
from scipy import stats as scipy_stats
from scipy.cluster.hierarchy import dendrogram, linkage


# ── Create Feature Embeddings ─────────────────────────────────

def create_pattern_embeddings(df):
    """
    Build numerical feature vectors for each trading day.
    Features: price stats, volume, returns, volatility.
    """
    print("\nCreating pattern embeddings...")

    embed_df = df.copy()

    # Basic features
    embed_df['Return'] = embed_df.groupby('Symbol')['Close'].pct_change()
    embed_df['Volatility'] = (embed_df['High'] - embed_df['Low']) / embed_df['Close']
    embed_df['Volume_Norm'] = embed_df.groupby('Symbol')['Volume'].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-8)
    )
    embed_df['Price_Norm'] = embed_df.groupby('Symbol')['Close'].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-8)
    )

    # Rolling stats (5-day)
    for col in ['Return', 'Volatility']:
        embed_df[f'{col}_MA5'] = embed_df.groupby('Symbol')[col].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )

    feature_cols = ['Return', 'Volatility', 'Volume_Norm', 'Price_Norm',
                    'Return_MA5', 'Volatility_MA5']
    embed_df = embed_df.dropna(subset=feature_cols)

    X = embed_df[feature_cols].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"  Embedding shape: {X_scaled.shape}")
    return X_scaled, embed_df, feature_cols


# ── K-Means Clustering ───────────────────────────────────────

def kmeans_clustering(X, k=5):
    """Run K-Means clustering."""
    print(f"\nRunning K-Means (k={k})...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    print(f"  Cluster sizes: {dict(zip(*np.unique(labels, return_counts=True)))}")
    return labels, kmeans


# ── Hierarchical Clustering ──────────────────────────────────

def hierarchical_clustering(X, n_clusters=5, output_dir=None):
    """Run Agglomerative clustering on a sample (full data is too large for memory)."""
    print(f"\nRunning Hierarchical Clustering (n_clusters={n_clusters})...")

    # Dendrogram on small sample
    dendro_size = min(500, len(X))
    np.random.seed(42)
    dendro_idx = np.random.choice(len(X), dendro_size, replace=False)
    linked = linkage(X[dendro_idx], method='ward')
    plt.figure(figsize=(14, 6))
    dendrogram(linked, truncate_mode='level', p=5, no_labels=True)
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Sample Index')
    plt.ylabel('Distance')
    plt.tight_layout()
    if output_dir:
        plt.savefig(os.path.join(output_dir, 'dendrogram.png'), dpi=150)
    plt.close()

    # Cluster on sampled data (AgglomerativeClustering needs O(n^2) memory)
    sample_size = min(10000, len(X))
    sample_idx = np.random.choice(len(X), sample_size, replace=False)
    agg = AgglomerativeClustering(n_clusters=n_clusters)
    labels = agg.fit_predict(X[sample_idx])
    print(f"  Clustered {sample_size} samples")
    print(f"  Cluster sizes: {dict(zip(*np.unique(labels, return_counts=True)))}")
    return labels, sample_idx


# ── DBSCAN Clustering ────────────────────────────────────────

def dbscan_clustering(X, sample_idx, eps=0.8, min_samples=10):
    """Run DBSCAN clustering on sampled data."""
    print(f"\nRunning DBSCAN (eps={eps}, min_samples={min_samples})...")
    X_sample = X[sample_idx]
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_sample)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    print(f"  Found {n_clusters} clusters, {n_noise} noise points")
    return labels


# ── Cluster Validation ───────────────────────────────────────

def validate_clusters(X, labels_dict, sample_idx=None):
    """Compute Silhouette score and Davies-Bouldin index for each clustering."""
    print("\n===== Cluster Validation =====")

    results = []
    for name, labels in labels_dict.items():
        # Use sampled X for sampled labels
        if name == 'K-Means':
            X_eval = X
        else:
            X_eval = X[sample_idx] if sample_idx is not None else X

        # Filter out noise points (-1) for DBSCAN
        valid = labels >= 0
        n_unique = len(set(labels[valid]))

        if n_unique < 2:
            print(f"  {name}: Not enough clusters for validation")
            continue

        # Sample for K-Means validation (too slow on 229K)
        if len(X_eval[valid]) > 15000:
            np.random.seed(42)
            sub = np.random.choice(np.sum(valid), 15000, replace=False)
            sil = silhouette_score(X_eval[valid][sub], labels[valid][sub])
            dbi = davies_bouldin_score(X_eval[valid][sub], labels[valid][sub])
        else:
            sil = silhouette_score(X_eval[valid], labels[valid])
            dbi = davies_bouldin_score(X_eval[valid], labels[valid])

        print(f"  {name}: Silhouette={sil:.4f}, Davies-Bouldin={dbi:.4f}")
        results.append({'Method': name, 'Silhouette': round(sil, 4),
                        'Davies-Bouldin': round(dbi, 4)})

    return pd.DataFrame(results)


# ── Grubbs' Test (from scratch) ──────────────────────────────

def grubbs_test(data, alpha=0.05):
    """
    Grubbs' test for detecting outliers (implemented from scratch).
    Returns indices of detected outliers.
    """
    data = np.array(data)
    outlier_indices = []

    while True:
        n = len(data)
        if n < 3:
            break

        mean = np.mean(data)
        std = np.std(data, ddof=1)

        if std == 0:
            break

        # Find the value farthest from the mean
        abs_devs = np.abs(data - mean)
        max_idx = np.argmax(abs_devs)
        G = abs_devs[max_idx] / std

        # Critical value using t-distribution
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

    for i in range(X.shape[1]):
        outlier_idx = grubbs_test(X[:, i])
        all_outliers.update(outlier_idx)

    print(f"  Grubbs' test detected {len(all_outliers)} outlier indices")
    return list(all_outliers)


# ── LOF Outlier Detection ────────────────────────────────────

def lof_detection(X, n_neighbors=20):
    """Detect outliers using Local Outlier Factor on sampled data."""
    print(f"\nRunning LOF (n_neighbors={n_neighbors})...")

    # Sample for LOF to avoid memory issues
    sample_size = min(10000, len(X))
    np.random.seed(42)
    lof_idx = np.random.choice(len(X), sample_size, replace=False)
    X_sample = X[lof_idx]

    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=0.02)
    labels = lof.fit_predict(X_sample)
    scores = -lof.negative_outlier_factor_

    outlier_count = np.sum(labels == -1)
    print(f"  LOF detected {outlier_count} outliers (from {sample_size} samples)")

    return labels, scores, lof_idx


# ── Visualizations ────────────────────────────────────────────

def visualize_clusters(X, labels, output_dir, method_name='KMeans', sample_idx=None):
    """Create t-SNE and PCA cluster visualizations."""
    print(f"\nVisualizing clusters ({method_name})...")

    # Use the right X for the labels
    if sample_idx is not None:
        X_data = X[sample_idx]
    else:
        X_data = X

    # Limit samples for t-SNE speed
    max_samples = min(3000, len(X_data))
    np.random.seed(42)
    idx = np.random.choice(len(X_data), max_samples, replace=False)
    X_sub = X_data[idx]
    labels_sub = labels[idx]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_sub)
    scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_sub,
                                cmap='tab10', alpha=0.5, s=10)
    axes[0].set_title(f'PCA - {method_name} Clusters')
    axes[0].set_xlabel('PC1')
    axes[0].set_ylabel('PC2')
    plt.colorbar(scatter1, ax=axes[0])

    # t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X_sub)
    scatter2 = axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels_sub,
                                cmap='tab10', alpha=0.5, s=10)
    axes[1].set_title(f't-SNE - {method_name} Clusters')
    axes[1].set_xlabel('t-SNE 1')
    axes[1].set_ylabel('t-SNE 2')
    plt.colorbar(scatter2, ax=axes[1])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'clusters_{method_name.lower()}.png'), dpi=150)
    plt.close()
    print(f"  Saved cluster visualization for {method_name}")


def outlier_report(embed_df, lof_labels, lof_scores, grubbs_outliers, lof_idx, output_dir):
    """Generate Top-5 anomalous trading sequences report."""
    print("\n===== OUTLIER REPORT: Top-5 Anomalous Trading Sequences =====")

    # Use LOF scores to rank outliers
    top5_local = np.argsort(lof_scores)[-5:][::-1]

    report = []
    for rank, local_idx in enumerate(top5_local, 1):
        global_idx = lof_idx[local_idx]
        if global_idx < len(embed_df):
            row = embed_df.iloc[global_idx]
            entry = {
                'Rank': rank,
                'Date': str(row.get('Date', 'N/A')),
                'Symbol': row.get('Symbol', 'N/A'),
                'Close': row.get('Close', 'N/A'),
                'Volume': row.get('Volume', 'N/A'),
                'LOF_Score': round(lof_scores[local_idx], 4),
                'Reason': 'Extreme LOF score — unusual price/volume pattern'
            }
            report.append(entry)
            print(f"\n  #{rank}: {entry['Symbol']} on {entry['Date']}")
            print(f"     Close={entry['Close']}, Volume={entry['Volume']}")
            print(f"     LOF Score={entry['LOF_Score']}")

    report_df = pd.DataFrame(report)
    report_df.to_csv(os.path.join(output_dir, 'outlier_report.csv'), index=False)
    print("\nSaved outlier report to outputs/")
    return report_df


# ── Main ──────────────────────────────────────────────────────

def run_clustering(df, output_dir):
    """Run all clustering tasks."""
    print("\n" + "="*60)
    print("  CLUSTERING & OUTLIER DETECTION")
    print("="*60)

    # Create embeddings
    X, embed_df, feature_cols = create_pattern_embeddings(df)

    # K-Means on full data (memory-efficient)
    kmeans_labels, kmeans_model = kmeans_clustering(X, k=5)

    # Hierarchical & DBSCAN on sampled data (need O(n^2) memory)
    hier_labels, sample_idx = hierarchical_clustering(X, n_clusters=5, output_dir=output_dir)
    dbscan_labels = dbscan_clustering(X, sample_idx, eps=0.8, min_samples=10)

    # Validation
    labels_dict = {
        'K-Means': kmeans_labels,
        'Hierarchical': hier_labels,
        'DBSCAN': dbscan_labels,
    }
    validation_df = validate_clusters(X, labels_dict, sample_idx)

    # Outlier detection (Grubbs on sample to avoid slowness)
    grubbs_sample = X[sample_idx]
    grubbs_outliers = detect_outliers_grubbs(grubbs_sample)
    lof_labels, lof_scores, lof_idx = lof_detection(X, n_neighbors=20)

    # Visualizations
    visualize_clusters(X, kmeans_labels, output_dir, 'KMeans')
    visualize_clusters(X, hier_labels, output_dir, 'Hierarchical', sample_idx)

    # Outlier report
    report_df = outlier_report(embed_df, lof_labels, lof_scores, grubbs_outliers, lof_idx, output_dir)

    # Save validation
    if len(validation_df) > 0:
        validation_df.to_csv(os.path.join(output_dir, 'cluster_validation.csv'), index=False)
        print("\nSaved cluster validation to outputs/")

    return kmeans_labels, validation_df, report_df


if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)
    df = pd.read_csv('data/NIFTY50_all.csv', parse_dates=['Date'])
    run_clustering(df, 'outputs')
