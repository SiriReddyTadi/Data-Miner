# Data Miner

A general-purpose, pip-installable CLI tool for interactive data mining. Upload any CSV dataset and run exploration, preprocessing, pattern mining, classification, and clustering — or use the preloaded NSE stock dataset.

## Installation

```bash
git clone https://github.com/revanthreddy0906/data-miner.git
cd data-miner
pip install .
```

After installation, the `dm` command is available system-wide.

## Usage

```bash
dm                              # Interactive menu (pick dataset + operations)
dm --data path/to/your.csv      # Use custom dataset
dm --nse                        # Use preloaded NSE dataset (skip prompts)
dm all                          # Run full pipeline
dm explore                      # Data Exploration & Dissimilarity
dm preprocess                   # Preprocessing & OLAP Cube
dm mine                         # Pattern Mining
dm classify                     # Classification
dm cluster                      # Clustering & Outlier Detection
dm --help                       # Show help
```

## Features

- **Interactive Column Mapping**: Auto-detects numeric, categorical, and datetime columns from any CSV and lets you pick which to use for grouping, analysis, and prediction.
- **Auto-Display Outputs**: Visualizations (PNGs) open automatically in Preview; tables (CSVs) print directly to the terminal.
- **View Outputs Menu**: Re-open any generated plot or table from the current session via the interactive "View Outputs" menu (`[7]` in the main menu).
- **Error-Proof & Dynamic**: Handles edge cases gracefully — constant columns, single-class targets, tiny datasets (<10 rows), non-UTF-8 encodings, and more. Each pipeline stage is independently wrapped so one failure never kills the run.

## Two Modes

### Custom Dataset
Upload your own CSV — the tool auto-detects column types and prompts you to pick:
- **Group-by column** (optional) — e.g. region, category, stock
- **Numeric columns** — columns for analysis
- **Date column** (optional)
- **Target column** (optional) — for classification

### NSE Preset
Use the preloaded NSE Nifty50 dataset with pre-configured columns — no prompts needed.

## Operations

Each operation has a sub-menu where you can run specific algorithms:

| Operation | Algorithms |
|-----------|-----------|
| **Exploration** | Basic Stats, Histograms, Jaccard Dissimilarity, Euclidean Dissimilarity |
| **Preprocessing** | Clean Data, Discretize, OLAP Cube, OLAP Queries, Visualize OLAP |
| **Pattern Mining** | Apriori, FP-Growth, PrefixSpan, Negative Patterns, Rule Evaluation |
| **Classification** | Decision Tree, Naive Bayes, SVM, Bagging, AdaBoost, Random Forest |
| **Clustering** | K-Means, Hierarchical, DBSCAN, Grubbs' Test, LOF |

## Project Structure

```
DM/
├── pyproject.toml          # Package config & entry point
├── dm_cli/                 # Source package
│   ├── app.py              # CLI entry point (interactive menus)
│   ├── config.py           # Column auto-detection & mapping
│   ├── utils.py            # Shared helpers (show_image, show_csv)
│   ├── exploration.py      # Stats, histograms, dissimilarity
│   ├── preprocessing.py    # Cleaning, discretization, OLAP cube
│   ├── pattern_mining.py   # Apriori, FP-Growth, PrefixSpan
│   ├── classification.py   # DT, NB, SVM, ensembles, SMOTE
│   └── clustering.py       # K-Means, Hierarchical, DBSCAN, outliers
├── data/                   # Preloaded NSE Nifty50 dataset
└── outputs/                # Generated visualizations & reports
```

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, mlxtend, Seaborn, Matplotlib, imbalanced-learn, SciPy

