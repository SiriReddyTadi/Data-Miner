"""
dm — NSE Stock Trading Anomaly Miner CLI
==========================================
Interactive menu-driven CLI for data mining operations.
Install with: pip install .
Run with: dm
"""

import os
import sys
import warnings
import time

warnings.filterwarnings('ignore')


# ── Colors ────────────────────────────────────────────────────

GREEN = '\033[92m'
WHITE = '\033[97m'
GRAY = '\033[90m'
YELLOW = '\033[93m'
CYAN = '\033[96m'
RED = '\033[91m'
BOLD = '\033[1m'
RESET = '\033[0m'
CHECK = f'{GREEN}✓{RESET}'


# ── Banner ────────────────────────────────────────────────────

BANNER = f"""
{GREEN} _   _  ____  _____
{GREEN}| \\ | |/ ___|| ____|
{GREEN}|  \\| |\\___ \\|  _|    {CYAN}NSE Stock Trading Anomaly Miner
{GREEN}| |\\  | ___) | |___   {GRAY}Data Mining CLI v1.0.0
{GREEN}|_| \\_||____/|_____|
{RESET}"""


# ── Helpers ───────────────────────────────────────────────────

def prompt(message, options):
    """Show a menu and return the user's choice."""
    print(f"\n{GREEN}{message}{RESET}\n")
    for key, desc in options:
        print(f"  {CYAN}[{key}]{RESET}  {desc}")
    print()
    choice = input(f"{GREEN}>{RESET} ").strip()
    return choice


def success(msg):
    print(f"\n  {CHECK} {msg}")


def error(msg):
    print(f"\n  {RED}✗ {msg}{RESET}")


def show_image(filepath):
    """Open an image in the default macOS viewer."""
    if os.path.exists(filepath):
        import subprocess
        subprocess.Popen(['open', filepath], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"  {GRAY}Opened: {os.path.basename(filepath)}{RESET}")


def timer(func, *args, **kwargs):
    """Run a function and print elapsed time."""
    start = time.time()
    result = func(*args, **kwargs)
    elapsed = time.time() - start
    print(f"\n  {GRAY}Completed in {elapsed:.1f}s{RESET}")
    return result


# ── Data Loading ──────────────────────────────────────────────

def ask_data_source():
    """Ask user for data source."""
    choice = prompt("Select data source:", [
        ("1", "Use default dataset (data/NIFTY50_all.csv)"),
        ("2", "Enter path to your CSV file"),
    ])

    if choice == '1':
        default = os.path.join(os.path.dirname(__file__), '..', 'data', 'NIFTY50_all.csv')
        if not os.path.exists(default):
            default = os.path.join('data', 'NIFTY50_all.csv')
        return default
    elif choice == '2':
        path = input(f"\n  {WHITE}CSV path:{RESET} ").strip()
        return path
    else:
        return None


def load_csv(data_path):
    """Load CSV into a DataFrame."""
    import pandas as pd

    if not os.path.exists(data_path):
        error(f"File not found: {data_path}")
        sys.exit(1)

    print(f"\n  Loading {WHITE}{data_path}{RESET}...")
    df = pd.read_csv(data_path, parse_dates=['Date'])
    df.sort_values(['Symbol', 'Date'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    success(f"Loaded {GREEN}{len(df)}{RESET} rows, {GREEN}{df['Symbol'].nunique()}{RESET} stocks")
    return df


# ── Exploration Menu ──────────────────────────────────────────

def menu_exploration(data_path, output_dir):
    """Data Exploration & Dissimilarity sub-menu."""
    from dm_cli.exploration import (load_data, compute_basic_stats,
                                     plot_histograms, compute_dissimilarity_matrix)

    df = load_data(data_path)

    while True:
        choice = prompt("Data Exploration & Dissimilarity:", [
            ("1", "Run All"),
            ("2", "Basic Statistics (mean, variance, std, skewness)"),
            ("3", "Histograms (Close price & Volume)"),
            ("4", "Jaccard Dissimilarity"),
            ("5", "Euclidean Dissimilarity"),
            ("0", "Back to main menu"),
        ])

        if choice == '1':
            timer(compute_basic_stats, df)
            timer(plot_histograms, df, output_dir)
            timer(compute_dissimilarity_matrix, df, output_dir)
            for f in ['histograms_close_price.png', 'histograms_volume.png', 'dissimilarity_heatmaps.png']:
                show_image(os.path.join(output_dir, f))
            success("All exploration tasks complete")
        elif choice == '2':
            timer(compute_basic_stats, df)
        elif choice == '3':
            timer(plot_histograms, df, output_dir)
            show_image(os.path.join(output_dir, 'histograms_close_price.png'))
            show_image(os.path.join(output_dir, 'histograms_volume.png'))
            success("Histograms saved and opened")
        elif choice == '4':
            from dm_cli.exploration import jaccard_dissimilarity
            timer(compute_dissimilarity_matrix, df, output_dir)
            show_image(os.path.join(output_dir, 'dissimilarity_heatmaps.png'))
            success("Dissimilarity heatmaps saved and opened")
        elif choice == '5':
            timer(compute_dissimilarity_matrix, df, output_dir)
            show_image(os.path.join(output_dir, 'dissimilarity_heatmaps.png'))
            success("Dissimilarity heatmaps saved and opened")
        elif choice == '0':
            return df
        else:
            error("Invalid choice")

    return df


# ── Preprocessing Menu ────────────────────────────────────────

def menu_preprocessing(df, output_dir):
    """Preprocessing & OLAP Cube sub-menu."""
    from dm_cli.preprocessing import (clean_data, integrate_data,
                                       discretize_price_volume, build_olap_cube,
                                       olap_queries, visualize_olap)

    while True:
        choice = prompt("Preprocessing & OLAP Cube:", [
            ("1", "Run All"),
            ("2", "Clean Data (fill missing, remove outliers)"),
            ("3", "Discretize Price/Volume (3×3 bins)"),
            ("4", "Build OLAP Cube [Stock × Time × Pattern]"),
            ("5", "OLAP Queries (slice, dice, roll-up, drill-down, pivot)"),
            ("6", "Visualize OLAP (heatmaps)"),
            ("0", "Back to main menu"),
        ])

        if choice == '1':
            df = timer(clean_data, df)
            df = timer(integrate_data, df)
            df = timer(discretize_price_volume, df)
            cube, stocks, tp, pt = timer(build_olap_cube, df)
            timer(olap_queries, cube, stocks, tp, pt, df)
            timer(visualize_olap, cube, stocks, tp, pt, output_dir)
            success("All preprocessing tasks complete")
        elif choice == '2':
            df = timer(clean_data, df)
            success("Data cleaned")
        elif choice == '3':
            df = timer(integrate_data, df)
            df = timer(discretize_price_volume, df)
            success("Price/Volume discretized into Low/Medium/High")
        elif choice == '4':
            if 'Pattern' not in df.columns:
                df = integrate_data(df)
                df = discretize_price_volume(df)
            cube, stocks, tp, pt = timer(build_olap_cube, df)
            success(f"OLAP cube built: shape {cube.shape}")
        elif choice == '5':
            if 'Pattern' not in df.columns:
                df = integrate_data(df)
                df = discretize_price_volume(df)
            cube, stocks, tp, pt = build_olap_cube(df)
            timer(olap_queries, cube, stocks, tp, pt, df)
        elif choice == '6':
            if 'Pattern' not in df.columns:
                df = integrate_data(df)
                df = discretize_price_volume(df)
            cube, stocks, tp, pt = build_olap_cube(df)
            timer(visualize_olap, cube, stocks, tp, pt, output_dir)
            show_image(os.path.join(output_dir, 'olap_heatmaps.png'))
            success("OLAP heatmaps saved and opened")
        elif choice == '0':
            return df
        else:
            error("Invalid choice")

    return df


# ── Pattern Mining Menu ───────────────────────────────────────

def menu_pattern_mining(df, output_dir):
    """Pattern Mining sub-menu."""
    from dm_cli.pattern_mining import (prepare_transactions, run_apriori,
                                        run_fp_growth, run_prefixspan,
                                        mine_negative_patterns, evaluate_patterns,
                                        top_patterns_table)

    while True:
        choice = prompt("Pattern Mining:", [
            ("1", "Run All"),
            ("2", "Apriori (frequent itemsets)"),
            ("3", "FP-Growth (frequent itemsets)"),
            ("4", "PrefixSpan (sequential patterns)"),
            ("5", "Negative Pattern Mining (absent sequences)"),
            ("6", "Evaluate Rules (lift, conviction)"),
            ("0", "Back to main menu"),
        ])

        if choice == '1':
            from dm_cli.pattern_mining import run_pattern_mining
            timer(run_pattern_mining, df, output_dir)
            success("All pattern mining tasks complete")
        elif choice == '2':
            tx_df, _ = prepare_transactions(df)
            items, rules = timer(run_apriori, tx_df, 0.02)
            success(f"Apriori found {len(items)} frequent itemsets")
        elif choice == '3':
            tx_df, _ = prepare_transactions(df)
            items = timer(run_fp_growth, tx_df, 0.02)
            success(f"FP-Growth found {len(items)} frequent itemsets")
        elif choice == '4':
            results, seqs = timer(run_prefixspan, df, 0.01)
            multi = [p for p, c in results if len(p) >= 2]
            success(f"PrefixSpan found {len(multi)} multi-item sequential patterns")
        elif choice == '5':
            results, seqs = run_prefixspan(df, 0.01)
            neg = timer(mine_negative_patterns, seqs, results, 0.01)
            success(f"Found {len(neg)} negative patterns")
        elif choice == '6':
            tx_df, _ = prepare_transactions(df)
            items, rules = run_apriori(tx_df, 0.02)
            timer(evaluate_patterns, rules, output_dir)
        elif choice == '0':
            return
        else:
            error("Invalid choice")


# ── Classification Menu ───────────────────────────────────────

def menu_classification(df, output_dir):
    """Classification sub-menu."""
    from dm_cli.classification import (prepare_features, apply_smote,
                                        plot_roc_curves, evaluate_all)
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    while True:
        choice = prompt("Classification:", [
            ("1", "Run All (all classifiers + SMOTE)"),
            ("2", "Decision Tree"),
            ("3", "Naive Bayes"),
            ("4", "SVM (Linear, C=100)"),
            ("5", "Bagging Classifier"),
            ("6", "AdaBoost"),
            ("7", "Random Forest"),
            ("0", "Back to main menu"),
        ])

        if choice == '0':
            return

        if choice == '1':
            from dm_cli.classification import run_classification
            timer(run_classification, df, output_dir)
            show_image(os.path.join(output_dir, 'roc_curves.png'))
            success("All classification tasks complete")
            continue

        # Single classifier mode
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.naive_bayes import GaussianNB
        from sklearn.svm import SVC
        from sklearn.ensemble import (BaggingClassifier, AdaBoostClassifier,
                                      RandomForestClassifier)
        import numpy as np

        model_map = {
            '2': ('Decision Tree', DecisionTreeClassifier(max_depth=10, random_state=42)),
            '3': ('Naive Bayes', GaussianNB()),
            '4': ('SVM (Linear)', SVC(kernel='linear', C=100, probability=True,
                                       random_state=42, max_iter=5000)),
            '5': ('Bagging', BaggingClassifier(n_estimators=50, random_state=42)),
            '6': ('AdaBoost', AdaBoostClassifier(n_estimators=50, random_state=42)),
            '7': ('Random Forest', RandomForestClassifier(n_estimators=100,
                                                           max_depth=15, random_state=42)),
        }

        if choice not in model_map:
            error("Invalid choice")
            continue

        name, model = model_map[choice]
        print(f"\n  Training {WHITE}{name}{RESET}...")

        X, y, _ = prepare_features(df)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )
        X_train, y_train = apply_smote(X_train, y_train)
        model.fit(X_train, y_train)
        evaluate_all({name: model}, X_test, y_test)
        success(f"{name} trained and evaluated")


# ── Clustering Menu ───────────────────────────────────────────

def menu_clustering(df, output_dir):
    """Clustering & Outlier Detection sub-menu."""
    from dm_cli.clustering import (create_pattern_embeddings, kmeans_clustering,
                                    hierarchical_clustering, dbscan_clustering,
                                    validate_clusters, detect_outliers_grubbs,
                                    lof_detection, visualize_clusters, outlier_report)

    while True:
        choice = prompt("Clustering & Outlier Detection:", [
            ("1", "Run All"),
            ("2", "K-Means (k=5)"),
            ("3", "Hierarchical / Agglomerative (dendrogram)"),
            ("4", "DBSCAN"),
            ("5", "Grubbs' Test (statistical outliers)"),
            ("6", "LOF — Local Outlier Factor"),
            ("7", "Visualize Clusters (PCA + t-SNE)"),
            ("0", "Back to main menu"),
        ])

        if choice == '0':
            return

        if choice == '1':
            from dm_cli.clustering import run_clustering
            timer(run_clustering, df, output_dir)
            for f in ['dendrogram.png', 'clusters_kmeans.png', 'clusters_hierarchical.png']:
                show_image(os.path.join(output_dir, f))
            success("All clustering tasks complete")
            continue

        X, embed_df, _ = create_pattern_embeddings(df)

        if choice == '2':
            labels, model = timer(kmeans_clustering, X, 5)
            success("K-Means clustering complete")
        elif choice == '3':
            labels, sample_idx = timer(hierarchical_clustering, X, 5, output_dir)
            show_image(os.path.join(output_dir, 'dendrogram.png'))
            success("Hierarchical clustering complete, dendrogram opened")
        elif choice == '4':
            # Need sample_idx from hierarchical first
            _, sample_idx = hierarchical_clustering(X, 5, output_dir)
            labels = timer(dbscan_clustering, X, sample_idx, 0.8, 10)
            success("DBSCAN clustering complete")
        elif choice == '5':
            import numpy as np
            sample_size = min(10000, len(X))
            np.random.seed(42)
            sample = X[np.random.choice(len(X), sample_size, replace=False)]
            outliers = timer(detect_outliers_grubbs, sample)
            success(f"Grubbs' test found {len(outliers)} outlier indices")
        elif choice == '6':
            lof_labels, lof_scores, lof_idx = timer(lof_detection, X, 20)
            report = outlier_report(embed_df, lof_labels, lof_scores, [], lof_idx, output_dir)
            success(f"LOF detected outliers, report saved")
        elif choice == '7':
            labels, _ = kmeans_clustering(X, 5)
            timer(visualize_clusters, X, labels, output_dir, 'KMeans')
            show_image(os.path.join(output_dir, 'clusters_kmeans.png'))
            success("Cluster visualization opened")
        else:
            error("Invalid choice")


# ── Run All Pipeline ──────────────────────────────────────────

def run_all_pipeline(data_path, output_dir):
    """Run all 5 units end-to-end."""
    from dm_cli.exploration import run_exploration
    from dm_cli.preprocessing import run_preprocessing
    from dm_cli.pattern_mining import run_pattern_mining
    from dm_cli.classification import run_classification
    from dm_cli.clustering import run_clustering

    start = time.time()
    print(f"\n{CYAN}Running full pipeline (Units I-V)...{RESET}\n")

    df, _ = run_exploration(data_path, output_dir)
    df, cube, stocks, tp, pt = run_preprocessing(df, output_dir)
    apriori_items, rules, seq_pats, neg_pats = run_pattern_mining(df, output_dir)
    models, results_df = run_classification(df, output_dir)
    cluster_labels, val_df, outlier_df = run_clustering(df, output_dir)

    elapsed = time.time() - start
    print(f"\n{GREEN}{'=' * 55}{RESET}")
    print(f"{GREEN}  SUMMARY{RESET}")
    print(f"{GREEN}{'=' * 55}{RESET}")
    print(f"  Rows processed:       {WHITE}{len(df)}{RESET}")
    print(f"  OLAP cube shape:      {WHITE}{cube.shape}{RESET}")
    print(f"  Frequent itemsets:    {WHITE}{len(apriori_items)}{RESET}")
    print(f"  Sequential patterns:  {WHITE}{len([p for p,c in seq_pats if len(p)>=2])}{RESET}")
    print(f"  Negative patterns:    {WHITE}{len(neg_pats)}{RESET}")
    print(f"  Classifiers tested:   {WHITE}{len(results_df)}{RESET}")
    if len(val_df) > 0:
        print(f"  Best silhouette:      {WHITE}{val_df['Silhouette'].max():.4f}{RESET}")
    print(f"  Outliers found:       {WHITE}{len(outlier_df)}{RESET}")
    print(f"  Time elapsed:         {WHITE}{elapsed:.1f}s{RESET}")
    print(f"  Outputs saved to:     {WHITE}{os.path.abspath(output_dir)}/{RESET}")
    print(f"{GREEN}{'=' * 55}{RESET}\n")


# ── Help Screen ───────────────────────────────────────────────

def show_help():
    print(BANNER)
    print(f"{GREEN}COMMANDS{RESET}")
    cmds = [
        ("dm",                    "Interactive menu"),
        ("dm all",                "Run full pipeline"),
        ("dm explore",            "Data Exploration & Dissimilarity"),
        ("dm preprocess",         "Preprocessing & OLAP Cube"),
        ("dm mine",               "Pattern Mining"),
        ("dm classify",           "Classification"),
        ("dm cluster",            "Clustering & Outlier Detection"),
        ("dm --help",             "Show help"),
        ("dm --version",          "Show version"),
    ]
    for cmd, desc in cmds:
        print(f"  {WHITE}{cmd:<28}{RESET}{desc}")

    print(f"\n{GREEN}OPTIONS{RESET}")
    opts = [
        ("--data, -d <path>",     "Path to input CSV file"),
        ("--output, -o <dir>",    "Output directory (default: outputs/)"),
    ]
    for opt, desc in opts:
        print(f"  {WHITE}{opt:<28}{RESET}{desc}")
    print()


# ── Main Menu ─────────────────────────────────────────────────

def main_menu(data_path, output_dir):
    """Main interactive loop."""
    df = None

    while True:
        choice = prompt("Select operation:", [
            ("1", "Data Exploration & Dissimilarity"),
            ("2", "Preprocessing & OLAP Cube"),
            ("3", "Pattern Mining"),
            ("4", "Classification"),
            ("5", "Clustering & Outlier Detection"),
            ("6", "Run All (Full Pipeline)"),
            ("0", "Exit"),
        ])

        if choice == '0':
            print(f"\n{GREEN}Bye!{RESET}\n")
            sys.exit(0)

        if choice == '6':
            run_all_pipeline(data_path, output_dir)
            continue

        # Load data if not yet loaded
        if df is None:
            df = load_csv(data_path)

        if choice == '1':
            df = menu_exploration(data_path, output_dir)
        elif choice == '2':
            df = menu_preprocessing(df, output_dir)
        elif choice == '3':
            if 'Pattern' not in df.columns:
                from dm_cli.preprocessing import run_preprocessing
                print(f"\n  {GRAY}Preprocessing required first...{RESET}")
                df, _, _, _, _ = run_preprocessing(df, output_dir)
            menu_pattern_mining(df, output_dir)
        elif choice == '4':
            menu_classification(df, output_dir)
        elif choice == '5':
            menu_clustering(df, output_dir)
        else:
            error("Invalid choice, try again")


# ── CLI Entry Point ───────────────────────────────────────────

def main():
    args = sys.argv[1:]
    data_path = None
    output_dir = 'outputs'
    command = None

    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ('--help', '-h'):
            show_help()
            sys.exit(0)
        elif arg in ('--version', '-v'):
            from dm_cli import __version__
            print(f"dm {GREEN}v{__version__}{RESET}")
            sys.exit(0)
        elif arg in ('--data', '-d') and i + 1 < len(args):
            data_path = args[i + 1]
            i += 2
            continue
        elif arg in ('--output', '-o') and i + 1 < len(args):
            output_dir = args[i + 1]
            i += 2
            continue
        elif arg in ('all', 'explore', 'preprocess', 'mine', 'classify', 'cluster'):
            command = arg
        else:
            error(f"Unknown argument: {arg}")
            show_help()
            sys.exit(1)
        i += 1

    os.makedirs(output_dir, exist_ok=True)

    # Default data path
    if data_path is None:
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        default = os.path.join(pkg_dir, '..', 'data', 'NIFTY50_all.csv')
        if os.path.exists(default):
            data_path = default

    # Direct command mode
    if command:
        if data_path is None:
            error("No dataset found. Use --data <path> to specify a CSV file.")
            sys.exit(1)

        print(BANNER)
        df = load_csv(data_path)

        if command == 'all':
            run_all_pipeline(data_path, output_dir)
        elif command == 'explore':
            menu_exploration(data_path, output_dir)
        elif command == 'preprocess':
            menu_preprocessing(df, output_dir)
        elif command == 'mine':
            from dm_cli.preprocessing import run_preprocessing
            df, _, _, _, _ = run_preprocessing(df, output_dir)
            menu_pattern_mining(df, output_dir)
        elif command == 'classify':
            menu_classification(df, output_dir)
        elif command == 'cluster':
            menu_clustering(df, output_dir)
        return

    # Interactive mode
    print(BANNER)

    if data_path is None:
        data_path = ask_data_source()
        if data_path is None:
            error("No data source selected")
            sys.exit(1)

    main_menu(data_path, output_dir)


if __name__ == '__main__':
    main()
