"""
Data Miner CLI
================
A general-purpose interactive data mining CLI.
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
BLUE = '\033[94m'
GRAY = '\033[90m'
YELLOW = '\033[93m'
CYAN = '\033[96m'
RED = '\033[91m'
BOLD = '\033[1m'
RESET = '\033[0m'
CHECK = f'{GREEN}✓{RESET}'


# ── Banner ────────────────────────────────────────────────────

BANNER = f"""
{GREEN}  ____        _          __  __ _
{GREEN} |  _ \\  __ _| |_ __ _  |  \\/  (_)_ __   ___ _ __
{GREEN} | | | |/ _` | __/ _` | | |\\/| | | '_ \\ / _ \\ '__|
{GREEN} | |_| | (_| | || (_| | | |  | | | | | |  __/ |
{GREEN} |____/ \\__,_|\\__\\__,_| |_|  |_|_|_| |_|\\___|_|
{RESET}
{BLUE} General-purpose Data Mining {GRAY}CLI v1.0.0{RESET}
"""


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
    """Open an image using the default system viewer."""
    if os.path.exists(filepath):
        if sys.platform == "win32":
            os.startfile(filepath)
        elif sys.platform == "darwin":
            import subprocess
            subprocess.Popen(['open', filepath], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            import subprocess
            subprocess.Popen(['xdg-open', filepath], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
    """Ask user for data source and return (data_path, is_nse)."""
    choice = prompt("Select data source:", [
        ("1", "Use preloaded NSE Nifty50 dataset"),
        ("2", "Upload your own CSV file"),
    ])

    if choice == '1':
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        default = os.path.join(pkg_dir, '..', 'data', 'NIFTY50_all.csv')
        if not os.path.exists(default):
            default = os.path.join('data', 'NIFTY50_all.csv')
        return default, True
    elif choice == '2':
        path = input(f"\n  {WHITE}CSV path:{RESET} ").strip()
        return path, False
    else:
        return None, False


def load_csv(data_path, config):
    """Load CSV into a DataFrame."""
    import pandas as pd

    if not os.path.exists(data_path):
        error(f"File not found: {data_path}")
        sys.exit(1)

    date_col = config.get('date_col')
    parse = [date_col] if date_col else None

    print(f"\n  Loading {WHITE}{data_path}{RESET}...")
    try:
        df = pd.read_csv(data_path, parse_dates=parse)
    except UnicodeDecodeError:
        df = pd.read_csv(data_path, parse_dates=parse, encoding='latin-1')
        print(f"  {GRAY}(loaded with latin-1 encoding){RESET}")

    group_col = config.get('group_col')
    if group_col and date_col and group_col in df.columns and date_col in df.columns:
        df.sort_values([group_col, date_col], inplace=True)
    df.reset_index(drop=True, inplace=True)

    group_msg = f", {GREEN}{df[group_col].nunique()}{RESET} groups" if group_col and group_col in df.columns else ""
    success(f"Loaded {GREEN}{len(df)}{RESET} rows, {GREEN}{len(df.columns)}{RESET} columns{group_msg}")
    return df


# ── Exploration Menu ──────────────────────────────────────────

def menu_exploration(data_path, output_dir, config):
    """Data Exploration & Dissimilarity sub-menu."""
    from dm_cli.exploration import (load_data, compute_basic_stats,
                                     plot_histograms, compute_dissimilarity_matrix)

    df = load_data(data_path, config)

    while True:
        choice = prompt("Data Exploration & Dissimilarity:", [
            ("1", "Run All"),
            ("2", "Basic Statistics (mean, variance, std, skewness)"),
            ("3", "Histograms"),
            ("4", "Jaccard Dissimilarity"),
            ("5", "Euclidean Dissimilarity"),
            ("0", "Back to main menu"),
        ])

        if choice == '1':
            timer(compute_basic_stats, df, config)
            timer(plot_histograms, df, output_dir, config)
            timer(compute_dissimilarity_matrix, df, output_dir, config)
            # Open generated images
            for f in os.listdir(output_dir):
                if f.startswith('histograms_') or f == 'dissimilarity_heatmaps.png':
                    show_image(os.path.join(output_dir, f))
            success("All exploration tasks complete")
        elif choice == '2':
            timer(compute_basic_stats, df, config)
        elif choice == '3':
            timer(plot_histograms, df, output_dir, config)
            for f in os.listdir(output_dir):
                if f.startswith('histograms_'):
                    show_image(os.path.join(output_dir, f))
            success("Histograms saved and opened")
        elif choice == '4':
            timer(compute_dissimilarity_matrix, df, output_dir, config)
            show_image(os.path.join(output_dir, 'dissimilarity_heatmaps.png'))
            success("Dissimilarity heatmaps saved and opened")
        elif choice == '5':
            timer(compute_dissimilarity_matrix, df, output_dir, config)
            show_image(os.path.join(output_dir, 'dissimilarity_heatmaps.png'))
            success("Dissimilarity heatmaps saved and opened")
        elif choice == '0':
            return df
        else:
            error("Invalid choice")

    return df


# ── Preprocessing Menu ────────────────────────────────────────

def menu_preprocessing(df, output_dir, config):
    """Preprocessing & OLAP Cube sub-menu."""
    from dm_cli.preprocessing import (clean_data, integrate_data,
                                       discretize_columns, build_olap_cube,
                                       olap_queries, visualize_olap)

    while True:
        choice = prompt("Preprocessing & OLAP Cube:", [
            ("1", "Run All"),
            ("2", "Clean Data (fill missing, remove outliers)"),
            ("3", "Discretize Columns (3-level bins)"),
            ("4", "Build OLAP Cube"),
            ("5", "OLAP Queries (slice, dice, roll-up, drill-down, pivot)"),
            ("6", "Visualize OLAP (heatmaps)"),
            ("0", "Back to main menu"),
        ])

        if choice == '1':
            df = timer(clean_data, df, config)
            df = timer(integrate_data, df, config)
            df = timer(discretize_columns, df, config)
            cube, groups, tp, pt = timer(build_olap_cube, df, config)
            if cube is not None:
                timer(olap_queries, cube, groups, tp, pt, df, config)
                timer(visualize_olap, cube, groups, tp, pt, output_dir, config)
                show_image(os.path.join(output_dir, 'olap_heatmaps.png'))
            success("All preprocessing tasks complete")
        elif choice == '2':
            df = timer(clean_data, df, config)
            success("Data cleaned")
        elif choice == '3':
            df = timer(integrate_data, df, config)
            df = timer(discretize_columns, df, config)
            success("Columns discretized into Low/Medium/High")
        elif choice == '4':
            if 'Pattern' not in df.columns:
                df = integrate_data(df, config)
                df = discretize_columns(df, config)
            cube, groups, tp, pt = timer(build_olap_cube, df, config)
            if cube is not None:
                success(f"OLAP cube built: shape {cube.shape}")
        elif choice == '5':
            if 'Pattern' not in df.columns:
                df = integrate_data(df, config)
                df = discretize_columns(df, config)
            cube, groups, tp, pt = build_olap_cube(df, config)
            if cube is not None:
                timer(olap_queries, cube, groups, tp, pt, df, config)
        elif choice == '6':
            if 'Pattern' not in df.columns:
                df = integrate_data(df, config)
                df = discretize_columns(df, config)
            cube, groups, tp, pt = build_olap_cube(df, config)
            if cube is not None:
                timer(visualize_olap, cube, groups, tp, pt, output_dir, config)
                show_image(os.path.join(output_dir, 'olap_heatmaps.png'))
                success("OLAP heatmaps saved and opened")
        elif choice == '0':
            return df
        else:
            error("Invalid choice")

    return df


# ── Pattern Mining Menu ───────────────────────────────────────

def menu_pattern_mining(df, output_dir, config):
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
            timer(run_pattern_mining, df, output_dir, config)
            success("All pattern mining tasks complete")
        elif choice == '2':
            tx_df, _ = prepare_transactions(df, config)
            if tx_df is not None:
                items, rules = timer(run_apriori, tx_df, 0.02)
                success(f"Apriori found {len(items)} frequent itemsets")
        elif choice == '3':
            tx_df, _ = prepare_transactions(df, config)
            if tx_df is not None:
                items = timer(run_fp_growth, tx_df, 0.02)
                success(f"FP-Growth found {len(items)} frequent itemsets")
        elif choice == '4':
            results, seqs = timer(run_prefixspan, df, config, 0.01)
            multi = [p for p, c in results if len(p) >= 2]
            success(f"PrefixSpan found {len(multi)} multi-item sequential patterns")
        elif choice == '5':
            results, seqs = run_prefixspan(df, config, 0.01)
            neg = timer(mine_negative_patterns, seqs, results, 0.01)
            success(f"Found {len(neg)} negative patterns")
        elif choice == '6':
            tx_df, _ = prepare_transactions(df, config)
            if tx_df is not None:
                items, rules = run_apriori(tx_df, 0.02)
                timer(evaluate_patterns, rules, output_dir)
        elif choice == '0':
            return
        else:
            error("Invalid choice")


# ── Classification Menu ───────────────────────────────────────

def menu_classification(df, output_dir, config):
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
            timer(run_classification, df, output_dir, config)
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

        X, y, _ = prepare_features(df, config)
        if X is None:
            error("Could not prepare features")
            continue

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

def menu_clustering(df, output_dir, config):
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
            timer(run_clustering, df, output_dir, config)
            for f in ['dendrogram.png', 'clusters_kmeans.png', 'clusters_hierarchical.png']:
                show_image(os.path.join(output_dir, f))
            success("All clustering tasks complete")
            continue

        X, embed_df, _ = create_pattern_embeddings(df, config)
        if X is None:
            error("Could not create embeddings")
            continue

        if choice == '2':
            labels, model = timer(kmeans_clustering, X, 5)
            success("K-Means clustering complete")
        elif choice == '3':
            labels, sample_idx = timer(hierarchical_clustering, X, 5, output_dir)
            show_image(os.path.join(output_dir, 'dendrogram.png'))
            success("Hierarchical clustering complete, dendrogram opened")
        elif choice == '4':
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
            report = outlier_report(embed_df, lof_labels, lof_scores, [], lof_idx,
                                    output_dir, config, df)
            success(f"LOF detected outliers, report saved")
        elif choice == '7':
            labels, _ = kmeans_clustering(X, 5)
            timer(visualize_clusters, X, labels, output_dir, 'KMeans')
            show_image(os.path.join(output_dir, 'clusters_kmeans.png'))
            success("Cluster visualization opened")
        else:
            error("Invalid choice")


# ── View Outputs Menu ─────────────────────────────────────────

def view_outputs_menu(output_dir):
    """Interactive menu to re-open any generated output file."""
    import pandas as pd
    from dm_cli.utils import show_image as _show_img, show_csv

    while True:
        # Scan output directory
        if not os.path.exists(output_dir):
            error("No outputs found yet. Run an operation first.")
            return

        files = sorted(os.listdir(output_dir))
        pngs = [f for f in files if f.endswith('.png')]
        csvs = [f for f in files if f.endswith('.csv')]
        all_files = pngs + csvs

        if not all_files:
            error("No output files found. Run an operation first.")
            return

        # Build menu
        options = []
        for i, f in enumerate(all_files, 1):
            icon = '📊' if f.endswith('.png') else '📋'
            options.append((str(i), f"{icon}  {f}"))
        options.append(('a', 'Open all images'))
        options.append(('0', 'Back'))

        choice = prompt("View Outputs:", options)

        if choice == '0':
            return
        elif choice.lower() == 'a':
            for f in pngs:
                _show_img(os.path.join(output_dir, f))
            if pngs:
                success(f"Opened {len(pngs)} images")
            else:
                error("No image files to open")
        elif choice.isdigit() and 1 <= int(choice) <= len(all_files):
            fname = all_files[int(choice) - 1]
            fpath = os.path.join(output_dir, fname)
            if fname.endswith('.png'):
                _show_img(fpath)
                success(f"Opened {fname}")
            elif fname.endswith('.csv'):
                try:
                    df = pd.read_csv(fpath)
                    show_csv(df, fname)
                except Exception as e:
                    error(f"Could not read {fname}: {e}")
        else:
            error("Invalid choice")


# ── Run All Pipeline ──────────────────────────────────────────

def run_all_pipeline(data_path, output_dir, config):
    """Run all operations end-to-end."""
    from dm_cli.exploration import run_exploration
    from dm_cli.preprocessing import run_preprocessing
    from dm_cli.pattern_mining import run_pattern_mining
    from dm_cli.classification import run_classification
    from dm_cli.clustering import run_clustering

    start = time.time()
    print(f"\n{CYAN}Running full pipeline...{RESET}\n")

    import pandas as pd

    # Each stage wrapped in try/except so one failure doesn't kill the run
    cube, groups, tp, pt = None, [], [], []
    apriori_items, rules, seq_pats, neg_pats = None, pd.DataFrame(), [], []
    models, results_df = {}, pd.DataFrame()
    cluster_labels, val_df, outlier_df = None, pd.DataFrame(), None

    try:
        df, _ = run_exploration(data_path, output_dir, config)
    except Exception as e:
        error(f"Exploration failed: {e}")
        from dm_cli.exploration import load_data
        df = load_data(data_path, config)

    try:
        df, cube, groups, tp, pt = run_preprocessing(df, output_dir, config)
    except Exception as e:
        error(f"Preprocessing failed: {e}")

    try:
        apriori_items, rules, seq_pats, neg_pats = run_pattern_mining(df, output_dir, config)
    except Exception as e:
        error(f"Pattern mining failed: {e}")

    try:
        models, results_df = run_classification(df, output_dir, config)
    except Exception as e:
        error(f"Classification failed: {e}")

    try:
        cluster_labels, val_df, outlier_df = run_clustering(df, output_dir, config)
    except Exception as e:
        error(f"Clustering failed: {e}")

    elapsed = time.time() - start
    print(f"\n{GREEN}{'=' * 55}{RESET}")
    print(f"{GREEN}  SUMMARY{RESET}")
    print(f"{GREEN}{'=' * 55}{RESET}")
    print(f"  Rows processed:       {WHITE}{len(df)}{RESET}")
    if cube is not None:
        print(f"  OLAP cube shape:      {WHITE}{cube.shape}{RESET}")
    if apriori_items is not None and len(apriori_items) > 0:
        print(f"  Frequent itemsets:    {WHITE}{len(apriori_items)}{RESET}")
    if seq_pats:
        print(f"  Sequential patterns:  {WHITE}{len([p for p,c in seq_pats if len(p)>=2])}{RESET}")
    if neg_pats:
        print(f"  Negative patterns:    {WHITE}{len(neg_pats)}{RESET}")
    if len(results_df) > 0:
        print(f"  Classifiers tested:   {WHITE}{len(results_df)}{RESET}")
    if val_df is not None and len(val_df) > 0 and 'Silhouette' in val_df.columns:
        print(f"  Best silhouette:      {WHITE}{val_df['Silhouette'].max():.4f}{RESET}")
    if outlier_df is not None and len(outlier_df) > 0:
        print(f"  Outliers found:       {WHITE}{len(outlier_df)}{RESET}")
    print(f"  Time elapsed:         {WHITE}{elapsed:.1f}s{RESET}")
    print(f"  Outputs saved to:     {WHITE}{os.path.abspath(output_dir)}/{RESET}")
    print(f"{GREEN}{'=' * 55}{RESET}\n")

    # Offer to view outputs
    view_outputs_menu(output_dir)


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
        ("--nse",                 "Use preloaded NSE dataset (skip prompts)"),
    ]
    for opt, desc in opts:
        print(f"  {WHITE}{opt:<28}{RESET}{desc}")
    print()


# ── Main Menu ─────────────────────────────────────────────────

def main_menu(data_path, output_dir, config):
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
            ("7", "View Outputs"),
            ("0", "Exit"),
        ])

        if choice == '0':
            print(f"\n{GREEN}Bye!{RESET}\n")
            sys.exit(0)

        if choice == '6':
            run_all_pipeline(data_path, output_dir, config)
            continue

        if choice == '7':
            view_outputs_menu(output_dir)
            continue

        # Load data if not yet loaded
        if df is None:
            df = load_csv(data_path, config)

        if choice == '1':
            df = menu_exploration(data_path, output_dir, config)
        elif choice == '2':
            df = menu_preprocessing(df, output_dir, config)
        elif choice == '3':
            if 'Pattern' not in df.columns:
                from dm_cli.preprocessing import run_preprocessing
                print(f"\n  {GRAY}Preprocessing required first...{RESET}")
                df, _, _, _, _ = run_preprocessing(df, output_dir, config)
            menu_pattern_mining(df, output_dir, config)
        elif choice == '4':
            menu_classification(df, output_dir, config)
        elif choice == '5':
            menu_clustering(df, output_dir, config)
        else:
            error("Invalid choice, try again")


# ── CLI Entry Point ───────────────────────────────────────────

def main():
    from dm_cli.config import nse_preset, ask_column_mapping

    args = sys.argv[1:]
    data_path = None
    output_dir = 'outputs'
    command = None
    use_nse = False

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
        elif arg == '--nse':
            use_nse = True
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

    # Clear previous session outputs to avoid cross-dataset mixing
    for old_file in os.listdir(output_dir):
        if old_file.endswith(('.png', '.csv')):
            os.remove(os.path.join(output_dir, old_file))

    # Determine data source and config
    if use_nse or data_path is None:
        # Check for bundled NSE dataset
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        nse_path = os.path.join(pkg_dir, '..', 'data', 'NIFTY50_all.csv')
        if not os.path.exists(nse_path):
            nse_path = os.path.join('data', 'NIFTY50_all.csv')

    # No command → interactive mode
    if command is None:
        print(BANNER)

        if data_path:
            # Custom CSV provided via --data
            import pandas as pd
            try:
                df_peek = pd.read_csv(data_path, nrows=100)
            except UnicodeDecodeError:
                df_peek = pd.read_csv(data_path, nrows=100, encoding='latin-1')
            config = ask_column_mapping(df_peek)
        elif use_nse:
            data_path = nse_path
            config = nse_preset()
            success("NSE preset applied (Symbol, Close, Volume)")
        else:
            # Ask user
            data_path, is_nse = ask_data_source()
            if data_path is None:
                error("No data source selected")
                sys.exit(1)
            if is_nse:
                config = nse_preset()
                success("NSE preset applied (Symbol, Close, Volume)")
            else:
                import pandas as pd
                try:
                    df_peek = pd.read_csv(data_path, nrows=100)
                except UnicodeDecodeError:
                    df_peek = pd.read_csv(data_path, nrows=100, encoding='latin-1')
                config = ask_column_mapping(df_peek)

        main_menu(data_path, output_dir, config)
        return

    # Direct command mode
    print(BANNER)

    if data_path:
        import pandas as pd
        try:
            df_peek = pd.read_csv(data_path, nrows=100)
        except UnicodeDecodeError:
            df_peek = pd.read_csv(data_path, nrows=100, encoding='latin-1')
        config = ask_column_mapping(df_peek)
    else:
        data_path = nse_path
        config = nse_preset()
        success("NSE preset applied")

    if command == 'all':
        run_all_pipeline(data_path, output_dir, config)
    else:
        df = load_csv(data_path, config)
        if command == 'explore':
            menu_exploration(data_path, output_dir, config)
        elif command == 'preprocess':
            menu_preprocessing(df, output_dir, config)
        elif command == 'mine':
            from dm_cli.preprocessing import run_preprocessing
            df, _, _, _, _ = run_preprocessing(df, output_dir, config)
            menu_pattern_mining(df, output_dir, config)
        elif command == 'classify':
            menu_classification(df, output_dir, config)
        elif command == 'cluster':
            menu_clustering(df, output_dir, config)

    print(f"\n{GREEN}✓ Done!{RESET}")


if __name__ == '__main__':
    main()
