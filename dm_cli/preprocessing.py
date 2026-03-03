"""
Data Preprocessing & OLAP Cube
================================
- Clean missing/noisy data
- Discretize price/volume into Low/Med/High bins
- Build 3D OLAP cube [Stock × TimePeriod × PatternType]
- Support roll-up, drill-down, slice, dice, pivot queries
- Visualize OLAP slices as heatmaps
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as scipy_stats


# ── Data Cleaning ─────────────────────────────────────────────

def clean_data(df):
    """
    Handle missing values and remove noisy outlier rows.
    - Forward-fill then backward-fill missing numeric values
    - Remove rows where Close or Volume Z-score > 3 (per stock)
    """
    print("\nCleaning data...")
    before = len(df)

    # Fill missing values
    numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Turnover']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df.groupby('Symbol')[col].transform(
                lambda x: x.ffill().bfill()
            )

    # Remove outliers using Z-score per stock (for Close and Volume)
    mask = pd.Series(True, index=df.index)
    for col in ['Close', 'Volume']:
        if col in df.columns:
            z = df.groupby('Symbol')[col].transform(
                lambda x: np.abs((x - x.mean()) / (x.std() + 1e-8))
            )
            mask = mask & (z < 3)

    df = df[mask].reset_index(drop=True)
    after = len(df)

    print(f"  Rows before: {before}, after cleaning: {after}")
    print(f"  Removed {before - after} noisy/outlier rows")
    return df


# ── Data Integration ──────────────────────────────────────────

def integrate_data(df):
    """Ensure consistent column types and formats."""
    df['Date'] = pd.to_datetime(df['Date'])
    df['Symbol'] = df['Symbol'].astype(str).str.strip()

    # Add time-period columns for OLAP
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Quarter'] = df['Date'].dt.quarter
    df['YearMonth'] = df['Date'].dt.to_period('M').astype(str)
    df['YearQuarter'] = df['Date'].dt.to_period('Q').astype(str)

    print(f"  Integrated data: {len(df)} rows, columns: {list(df.columns)}")
    return df


# ── Discretization ────────────────────────────────────────────

def discretize_price_volume(df):
    """
    Bin Close price and Volume into 3 categories each: Low, Medium, High.
    Creates a 3×3 pattern grid.
    """
    print("\nDiscretizing price and volume into 3 bins each...")

    # Discretize Close price
    df['Price_Bin'] = pd.qcut(
        df['Close'], q=3, labels=['Low', 'Medium', 'High'], duplicates='drop'
    )

    # Discretize Volume
    df['Volume_Bin'] = pd.qcut(
        df['Volume'], q=3, labels=['Low', 'Medium', 'High'], duplicates='drop'
    )

    # Combined pattern label (e.g., "High_Price_Low_Volume")
    df['Pattern'] = df['Price_Bin'].astype(str) + '_Price_' + df['Volume_Bin'].astype(str) + '_Vol'

    print("  Pattern distribution:")
    print(df['Pattern'].value_counts().to_string())
    return df


# ── OLAP Cube ─────────────────────────────────────────────────

def build_olap_cube(df):
    """
    Build a 3D OLAP cube: [Stock × TimePeriod × PatternType]
    Each cell = count of that pattern for that stock in that time period.
    """
    print("\nBuilding 3D OLAP Cube [Stock × TimePeriod × PatternType]...")

    stocks = sorted(df['Symbol'].unique())
    time_periods = sorted(df['YearMonth'].unique())
    pattern_types = sorted(df['Pattern'].dropna().unique())

    # Create 3D array
    cube = np.zeros((len(stocks), len(time_periods), len(pattern_types)), dtype=int)

    # Fill the cube
    for idx, row in df.iterrows():
        if pd.isna(row['Pattern']):
            continue
        s = stocks.index(row['Symbol'])
        t = time_periods.index(row['YearMonth'])
        p = pattern_types.index(row['Pattern'])
        cube[s, t, p] += 1

    print(f"  Cube shape: {cube.shape}")
    print(f"  Dimensions: {len(stocks)} stocks × {len(time_periods)} months × {len(pattern_types)} patterns")

    return cube, stocks, time_periods, pattern_types


# ── OLAP Queries ──────────────────────────────────────────────

def olap_queries(cube, stocks, time_periods, pattern_types, df):
    """Demonstrate OLAP operations: slice, dice, roll-up, drill-down, pivot."""
    print("\n===== OLAP Queries =====")

    # 1. SLICE - Fix one dimension (first stock)
    print(f"\n1. SLICE: Data for '{stocks[0]}' across all time periods:")
    stock_slice = cube[0, :, :]  # All time periods, all patterns for first stock
    print(f"   Shape: {stock_slice.shape}, Total count: {stock_slice.sum()}")

    # 2. DICE - Sub-cube (first 3 stocks, first 6 months)
    print(f"\n2. DICE: First 3 stocks × First 6 months:")
    dice_result = cube[:3, :6, :]
    print(f"   Shape: {dice_result.shape}, Total count: {dice_result.sum()}")

    # 3. ROLL-UP (monthly → quarterly)
    print("\n3. ROLL-UP: Monthly → Quarterly aggregation")
    quarterly_data = df.groupby(['Symbol', 'YearQuarter', 'Pattern']).size().reset_index(name='Count')
    print(f"   Quarterly records: {len(quarterly_data)}")
    print(quarterly_data.head(10).to_string())

    # 4. DRILL-DOWN (quarterly → monthly)
    print("\n4. DRILL-DOWN: Quarterly → Monthly (showing first quarter detail)")
    if len(time_periods) > 0:
        first_quarter = df['YearQuarter'].iloc[0]
        drill = df[df['YearQuarter'] == first_quarter].groupby(
            ['Symbol', 'YearMonth', 'Pattern']
        ).size().reset_index(name='Count')
        print(f"   Monthly detail for {first_quarter}: {len(drill)} records")
        print(drill.head(10).to_string())

    # 5. PIVOT - Stocks × Patterns (total counts)
    print("\n5. PIVOT: Stocks × Pattern Types (total counts)")
    pivot_table = df.pivot_table(
        index='Symbol', columns='Pattern', aggfunc='size', fill_value=0
    )
    print(pivot_table.head(10).to_string())

    return quarterly_data, pivot_table


# ── OLAP Visualization ───────────────────────────────────────

def visualize_olap(cube, stocks, time_periods, pattern_types, output_dir):
    """Create heatmap visualizations of OLAP cube slices."""
    print("\nVisualizing OLAP cube...")

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Heatmap 1: Stock × Pattern (summed over time)
    stock_pattern = cube.sum(axis=1)  # Sum over time dimension
    sns.heatmap(stock_pattern, xticklabels=pattern_types, yticklabels=stocks,
                cmap='YlGnBu', ax=axes[0], annot=False)
    axes[0].set_title('OLAP: Stock × Pattern Type (Summed Over Time)')
    axes[0].set_xlabel('Pattern Type')
    axes[0].set_ylabel('Stock')
    axes[0].tick_params(axis='x', rotation=45, labelsize=7)
    axes[0].tick_params(axis='y', labelsize=7)

    # Heatmap 2: Time × Pattern (summed over stocks, last 24 months)
    last_n = min(24, cube.shape[1])
    time_pattern = cube[:, -last_n:, :].sum(axis=0)  # Sum over stocks
    tp_labels = time_periods[-last_n:]
    sns.heatmap(time_pattern, xticklabels=pattern_types, yticklabels=tp_labels,
                cmap='OrRd', ax=axes[1], annot=False)
    axes[1].set_title(f'OLAP: Time × Pattern (Last {last_n} Months, All Stocks)')
    axes[1].set_xlabel('Pattern Type')
    axes[1].set_ylabel('Time Period')
    axes[1].tick_params(axis='x', rotation=45, labelsize=7)
    axes[1].tick_params(axis='y', labelsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'olap_heatmaps.png'), dpi=150)
    plt.close()
    print("Saved OLAP heatmaps to outputs/")


# ── Main ──────────────────────────────────────────────────────

def run_preprocessing(df, output_dir):
    """Run all preprocessing tasks."""
    print("\n" + "="*60)
    print("  DATA PREPROCESSING & OLAP CUBE")
    print("="*60)

    df = clean_data(df)
    df = integrate_data(df)
    df = discretize_price_volume(df)
    cube, stocks, time_periods, pattern_types = build_olap_cube(df)
    quarterly_data, pivot_table = olap_queries(cube, stocks, time_periods, pattern_types, df)
    visualize_olap(cube, stocks, time_periods, pattern_types, output_dir)

    return df, cube, stocks, time_periods, pattern_types


if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)
    data = pd.read_csv('data/NIFTY50_all.csv', parse_dates=['Date'])
    run_preprocessing(data, 'outputs')
