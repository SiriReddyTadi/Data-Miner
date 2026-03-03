"""
config.py — Column Auto-Detection & User Selection
=====================================================
Detects column types from any CSV and lets the user map them
for use across all data mining operations.
"""

import numpy as np
import pandas as pd


# ── Colors (reuse from app) ──────────────────────────────────

GREEN = '\033[92m'
WHITE = '\033[97m'
GRAY = '\033[90m'
YELLOW = '\033[93m'
CYAN = '\033[96m'
RESET = '\033[0m'


# ── Column Detection ─────────────────────────────────────────

def detect_columns(df):
    """
    Auto-detect column types from a DataFrame.
    Returns dict with 'numeric', 'categorical', 'datetime' lists.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()

    # Also check object columns that might be dates
    for col in df.select_dtypes(include=['object']).columns:
        try:
            pd.to_datetime(df[col].head(100))
            datetime_cols.append(col)
        except:
            pass

    categorical_cols = [
        c for c in df.columns
        if c not in numeric_cols and c not in datetime_cols
    ]

    return {
        'numeric': numeric_cols,
        'categorical': categorical_cols,
        'datetime': datetime_cols,
    }


# ── NSE Preset ────────────────────────────────────────────────

def nse_preset():
    """Pre-configured column mapping for the bundled NSE Nifty50 dataset."""
    return {
        'group_col': 'Symbol',
        'numeric_cols': ['Close', 'Volume'],
        'date_col': 'Date',
        'target_col': None,          # auto-generate from Close
        'all_numeric': ['Open', 'High', 'Low', 'Close', 'Volume', 'Prev Close'],
        'is_nse': True,
    }


# ── Interactive Column Mapping ────────────────────────────────

def ask_column_mapping(df):
    """
    Prompt user to select columns for analysis.
    Returns a config dict used by all modules.
    """
    detected = detect_columns(df)

    print(f"\n{GREEN}Detected columns:{RESET}")
    if detected['numeric']:
        print(f"  {WHITE}Numeric:{RESET}     {', '.join(detected['numeric'])}")
    if detected['categorical']:
        print(f"  {WHITE}Categorical:{RESET} {', '.join(detected['categorical'])}")
    if detected['datetime']:
        print(f"  {WHITE}Datetime:{RESET}    {', '.join(detected['datetime'])}")

    # ── Group-by column (optional) ──
    group_col = None
    if detected['categorical']:
        print(f"\n{GREEN}Select group-by column (e.g. category, region, stock):{RESET}")
        for i, col in enumerate(detected['categorical'], 1):
            unique = df[col].nunique()
            print(f"  {CYAN}[{i}]{RESET}  {col}  ({unique} unique values)")
        print(f"  {CYAN}[0]{RESET}  Skip (no grouping)")

        choice = input(f"{GREEN}>{RESET} ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(detected['categorical']):
            group_col = detected['categorical'][int(choice) - 1]
            print(f"  → Group-by: {WHITE}{group_col}{RESET}")

    # ── Numeric columns ──
    print(f"\n{GREEN}Select numeric columns for analysis (comma-separated numbers):{RESET}")
    for i, col in enumerate(detected['numeric'], 1):
        print(f"  {CYAN}[{i}]{RESET}  {col}")
    print(f"  {CYAN}[a]{RESET}  All numeric columns")

    choice = input(f"{GREEN}>{RESET} ").strip()
    if choice.lower() == 'a':
        numeric_cols = detected['numeric']
    else:
        indices = [int(x.strip()) for x in choice.split(',') if x.strip().isdigit()]
        numeric_cols = [detected['numeric'][i-1] for i in indices
                       if 1 <= i <= len(detected['numeric'])]

    if not numeric_cols:
        numeric_cols = detected['numeric'][:2]  # fallback to first 2

    print(f"  → Selected: {WHITE}{', '.join(numeric_cols)}{RESET}")

    # ── Date column (optional) ──
    date_col = None
    if detected['datetime']:
        if len(detected['datetime']) == 1:
            date_col = detected['datetime'][0]
            print(f"\n  → Date column: {WHITE}{date_col}{RESET} (auto-detected)")
        else:
            print(f"\n{GREEN}Select date column:{RESET}")
            for i, col in enumerate(detected['datetime'], 1):
                print(f"  {CYAN}[{i}]{RESET}  {col}")
            print(f"  {CYAN}[0]{RESET}  Skip")
            choice = input(f"{GREEN}>{RESET} ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(detected['datetime']):
                date_col = detected['datetime'][int(choice) - 1]

    # ── Target column for classification (optional) ──
    print(f"\n{GREEN}Select target column for classification (optional):{RESET}")
    for i, col in enumerate(numeric_cols, 1):
        print(f"  {CYAN}[{i}]{RESET}  {col}")
    print(f"  {CYAN}[0]{RESET}  Auto-generate (predict if next value goes up/down)")

    choice = input(f"{GREEN}>{RESET} ").strip()
    target_col = None
    if choice.isdigit() and 1 <= int(choice) <= len(numeric_cols):
        target_col = numeric_cols[int(choice) - 1]

    config = {
        'group_col': group_col,
        'numeric_cols': numeric_cols,
        'date_col': date_col,
        'target_col': target_col,
        'all_numeric': detected['numeric'],
        'is_nse': False,
    }

    print(f"\n  {GREEN}✓ Configuration saved{RESET}")
    return config
