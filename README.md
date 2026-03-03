# NSE Stock Trading Anomaly Miner

A pip-installable CLI tool for mining trading anomalies in NSE stock data using data mining techniques — pattern mining, classification, clustering, and outlier detection.

## Installation

```bash
git clone <repo-url>
cd DM
pip install .
```

After installation, the `dm` command is available system-wide.

## Usage

```bash
dm                              # Interactive menu
dm --data path/to/your.csv      # Use custom dataset
dm all                          # Run full pipeline
dm explore                      # Data Exploration & Dissimilarity
dm preprocess                   # Preprocessing & OLAP Cube
dm mine                         # Pattern Mining
dm classify                     # Classification
dm cluster                      # Clustering & Outlier Detection
dm --help                       # Show help
```

Each operation has a sub-menu where you can run individual algorithms:

| Operation | Algorithms |
|-----------|-----------|
| **Exploration** | Basic Stats, Histograms, Jaccard Dissimilarity, Euclidean Dissimilarity |
| **Preprocessing** | Clean Data, Discretize, OLAP Cube, OLAP Queries, Visualize OLAP |
| **Pattern Mining** | Apriori, FP-Growth, PrefixSpan, Negative Patterns, Rule Evaluation |
| **Classification** | Decision Tree, Naive Bayes, SVM, Bagging, AdaBoost, Random Forest |
| **Clustering** | K-Means, Hierarchical, DBSCAN, Grubbs' Test, LOF |

## Dataset Format

Your CSV needs these columns:

| Column | Description |
|--------|-------------|
| `Date` | Trading date |
| `Symbol` | Stock identifier |
| `Open`, `High`, `Low`, `Close` | Price columns |
| `Volume` | Trade volume |
| `Prev Close` | Previous day's close price |

A default Nifty50 dataset (~235K rows, 50 stocks) is included in `data/`.

## Project Structure

```
DM/
├── pyproject.toml          # Package config & entry point
├── dm_cli/                 # Source package
│   ├── app.py              # CLI entry point (interactive menus)
│   ├── exploration.py      # Stats, histograms, dissimilarity
│   ├── preprocessing.py    # Cleaning, discretization, OLAP cube
│   ├── pattern_mining.py   # Apriori, FP-Growth, PrefixSpan, negative patterns
│   ├── classification.py   # DT, NB, SVM, ensembles, SMOTE
│   └── clustering.py       # K-Means, Hierarchical, DBSCAN, outliers
├── data/                   # Nifty50 dataset
└── outputs/                # Generated visualizations & reports
```

## Key Outputs

All outputs are saved to `outputs/` and automatically opened in Preview on macOS.

- **Heatmaps**: dissimilarity matrices, OLAP cube slices
- **Histograms**: close price and volume distributions
- **ROC Curves**: classifier performance comparison
- **Cluster Plots**: PCA and t-SNE visualizations
- **Dendrogram**: hierarchical clustering structure
- **CSV Reports**: top patterns, classifier metrics, outlier report

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, mlxtend, Seaborn, Matplotlib, imbalanced-learn, SciPy
