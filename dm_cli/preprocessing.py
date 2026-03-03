"""
Data Preprocessing & OLAP Cube
================================
- Clean missing/noisy data
- Discretize numeric columns into Low/Med/High bins
- Build 3D OLAP cube [Group × TimePeriod × PatternType]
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
from dm_cli.utils import show_image


# ── Data Cleaning ─────────────────────────────────────────────

def clean_data(df, config):
    """
    Handle missing values and remove noisy outlier rows.
    - Forward-fill then backward-fill missing numeric values
    - Remove rows where Z-score > 3 for selected numeric columns (per group)
    """
    print("\nCleaning data...")
    numeric_cols = config.get('numeric_cols', [])
    group_col = config.get('group_col')

    before = len(df)

    # Fill missing values
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].ffill().bfill()

    # Remove outliers (Z-score > 3) per group
    if numeric_cols:
        cols_present = [c for c in numeric_cols if c in df.columns]
        if group_col and group_col in df.columns:
            mask = pd.Series(True, index=df.index)
            for col in cols_present:
                group_std = df.groupby(group_col)[col].transform('std')
                # Skip columns where any group has zero std
                if (group_std == 0).any() or group_std.isna().all():
                    continue
                z = df.groupby(group_col)[col].transform(
                    lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
                ).abs()
                mask = mask & (z < 3)
            df = df[mask].copy()
        else:
            mask = pd.Series(True, index=df.index)
            for col in cols_present:
                std = df[col].std()
                if std == 0 or pd.isna(std):
                    continue
                z = ((df[col] - df[col].mean()) / std).abs()
                mask = mask & (z < 3)
            df = df[mask].copy()

    after = len(df)
    print(f"  Removed {before - after} outlier rows ({before} → {after})")
    return df


# ── Data Integration ──────────────────────────────────────────

def integrate_data(df, config):
    """Ensure consistent column types and formats."""
    print("\nIntegrating data...")
    date_col = config.get('date_col')
    group_col = config.get('group_col')

    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df['Month'] = df[date_col].dt.to_period('M').astype(str)
        if hasattr(df[date_col].dt, 'day_name'):
            df['Day'] = df[date_col].dt.day_name()

    if group_col and group_col in df.columns:
        df[group_col] = df[group_col].astype(str)

    print(f"  Columns: {len(df.columns)}, Rows: {len(df)}")
    return df


# ── Discretization ────────────────────────────────────────────

def discretize_columns(df, config):
    """
    Bin selected numeric columns into 3 categories each: Low, Medium, High.
    Creates a pattern column from the combination.
    """
    print("\nDiscretizing numeric columns into Low/Medium/High...")
    numeric_cols = config.get('numeric_cols', [])
    group_col = config.get('group_col')

    bin_cols = []
    for col in numeric_cols:
        if col not in df.columns:
            continue

        n_unique = df[col].nunique()
        bin_name = f'{col}_Bin'

        if n_unique <= 1:
            # Skip constant columns
            print(f"  {col} → skipped (only {n_unique} unique value)")
            continue

        if n_unique == 2:
            # Binary column — use Low/High
            labels = ['Low', 'High']
            try:
                df[bin_name] = pd.qcut(df[col].rank(method='first'), q=2,
                                       labels=labels, duplicates='drop')
            except ValueError:
                df[bin_name] = pd.cut(df[col], bins=2, labels=labels)
        else:
            # Try 3-bin qcut, fall back if duplicate edges collapse bins
            labels_3 = ['Low', 'Medium', 'High']
            try:
                df[bin_name] = pd.qcut(df[col], q=3, labels=labels_3,
                                       duplicates='drop')
            except ValueError:
                try:
                    df[bin_name] = pd.cut(df[col], bins=3, labels=labels_3)
                except ValueError:
                    df[bin_name] = pd.qcut(df[col].rank(method='first'), q=3,
                                           labels=labels_3, duplicates='drop')

        bin_cols.append(bin_name)
        print(f"  {col} → {bin_name}: {df[bin_name].value_counts().to_dict()}")

    # Create combined pattern (use first 3 bin cols to avoid explosion)
    pattern_bins = bin_cols[:3]
    if pattern_bins:
        df['Pattern'] = df[pattern_bins].astype(str).agg('_'.join, axis=1)
        print(f"  Pattern built from: {', '.join(c.replace('_Bin','') for c in pattern_bins)}")
        print(f"  Created {df['Pattern'].nunique()} unique patterns")

    # Direction (if we have a group column and first numeric col)
    if group_col and group_col in df.columns and numeric_cols:
        first_num = numeric_cols[0]
        if first_num in df.columns:
            df['Direction'] = df.groupby(group_col)[first_num].diff().apply(
                lambda x: 'Up' if x > 0 else 'Down' if x < 0 else 'Flat'
            )

    return df


# ── OLAP Cube ─────────────────────────────────────────────────

def build_olap_cube(df, config):
    """
    Build a 3D OLAP cube: [Group × TimePeriod × PatternType]
    Each cell = count of that pattern for that group in that time period.
    """
    group_col = config.get('group_col')
    date_col = config.get('date_col')

    print("\nBuilding 3D OLAP Cube [Group × TimePeriod × PatternType]...")

    if 'Pattern' not in df.columns:
        print("  No Pattern column found. Discretize first.")
        return None, [], [], []

    # Use Month if available, else create a dummy period
    if 'Month' in df.columns:
        time_col = 'Month'
    elif date_col and date_col in df.columns:
        df['Month'] = df[date_col].dt.to_period('M').astype(str)
        time_col = 'Month'
    else:
        df['Period'] = 'All'
        time_col = 'Period'

    # Use group_col or a dummy group
    if group_col and group_col in df.columns:
        grp = group_col
    else:
        df['_Group'] = 'All'
        grp = '_Group'

    groups = sorted(df[grp].unique())
    time_periods = sorted(df[time_col].unique())
    pattern_types = sorted(df['Pattern'].unique())

    cube = np.zeros((len(groups), len(time_periods), len(pattern_types)), dtype=int)
    group_idx = {g: i for i, g in enumerate(groups)}
    time_idx = {t: i for i, t in enumerate(time_periods)}
    pat_idx = {p: i for i, p in enumerate(pattern_types)}

    for _, row in df.iterrows():
        g, t, p = row[grp], row[time_col], row['Pattern']
        if g in group_idx and t in time_idx and p in pat_idx:
            cube[group_idx[g], time_idx[t], pat_idx[p]] += 1

    print(f"  Cube shape: {cube.shape}")
    print(f"  Dimensions: {len(groups)} groups × {len(time_periods)} periods × {len(pattern_types)} patterns")
    return cube, groups, time_periods, pattern_types


# ── OLAP Queries ──────────────────────────────────────────────

def olap_queries(cube, groups, time_periods, pattern_types, df, config):
    """Demonstrate OLAP operations: slice, dice, roll-up, drill-down, pivot."""
    print("\nOLAP Queries:")

    # 1. Slice — first group, all times
    if len(groups) > 0:
        print(f"\n  1. SLICE: '{groups[0]}' across all time periods")
        slice_data = cube[0, :, :]
        print(f"     Shape: {slice_data.shape}, Total: {slice_data.sum()}")

    # 2. Dice — first 3 groups, first 5 periods
    g_end = min(3, len(groups))
    t_end = min(5, len(time_periods))
    if g_end > 0 and t_end > 0:
        dice = cube[:g_end, :t_end, :]
        print(f"\n  2. DICE: {groups[:g_end]} × first {t_end} periods")
        print(f"     Shape: {dice.shape}, Total: {dice.sum()}")

    # 3. Roll-up — sum across time
    rollup = cube.sum(axis=1)
    print(f"\n  3. ROLL-UP: Sum across time → shape {rollup.shape}")
    print(f"     Total: {rollup.sum()}")

    # 4. Drill-down — first group (truncate columns for readability)
    if len(groups) > 0:
        drill = cube[0, :, :]
        print(f"\n  4. DRILL-DOWN: '{groups[0]}' by period × pattern")
        max_pat = min(10, len(pattern_types))
        max_time = min(8, len(time_periods))
        drill_df = pd.DataFrame(drill[:max_time, :max_pat],
                                 index=time_periods[:max_time],
                                 columns=pattern_types[:max_pat])
        if len(pattern_types) > max_pat or len(time_periods) > max_time:
            print(f"     (showing top {max_time} periods × {max_pat} patterns)")
        print(drill_df.to_string())

    # 5. Pivot — groups vs patterns (summed over time, truncated)
    pivot = cube.sum(axis=1)
    max_pat = min(10, len(pattern_types))
    max_grp = min(8, len(groups))
    pivot_df = pd.DataFrame(pivot[:max_grp, :max_pat],
                             index=groups[:max_grp],
                             columns=pattern_types[:max_pat])
    print(f"\n  5. PIVOT: Groups × Patterns")
    if len(pattern_types) > max_pat or len(groups) > max_grp:
        print(f"     (showing top {max_grp} groups × {max_pat} patterns)")
    print(pivot_df.to_string())


# ── OLAP Visualization ───────────────────────────────────────

def visualize_olap(cube, groups, time_periods, pattern_types, output_dir, config):
    """Create heatmap visualizations of OLAP cube slices."""
    print("\nVisualizing OLAP cube...")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # 1. Groups × Patterns (summed over time)
    rollup = cube.sum(axis=1)
    max_g = min(20, len(groups))
    sns.heatmap(rollup[:max_g, :], xticklabels=pattern_types,
                yticklabels=groups[:max_g], cmap='YlOrRd', ax=axes[0])
    axes[0].set_title('Groups × Patterns (summed over time)')
    axes[0].tick_params(axis='both', labelsize=7)

    # 2. Time × Patterns (summed over groups)
    time_rollup = cube.sum(axis=0)
    max_t = min(30, len(time_periods))
    sns.heatmap(time_rollup[:max_t, :], xticklabels=pattern_types,
                yticklabels=time_periods[:max_t], cmap='Blues', ax=axes[1])
    axes[1].set_title('Time × Patterns (summed over groups)')
    axes[1].tick_params(axis='both', labelsize=7)

    plt.tight_layout()
    fpath = os.path.join(output_dir, 'olap_heatmaps.png')
    plt.savefig(fpath, dpi=150)
    plt.close()
    show_image(fpath)
    print("OLAP heatmaps saved and opened")


# ── Main ──────────────────────────────────────────────────────

def run_preprocessing(df, output_dir, config):
    """Run all preprocessing tasks."""
    print("\n" + "="*60)
    print("  DATA PREPROCESSING & OLAP CUBE")
    print("="*60)

    df = clean_data(df, config)
    df = integrate_data(df, config)
    df = discretize_columns(df, config)
    cube, groups, time_periods, pattern_types = build_olap_cube(df, config)
    if cube is not None:
        olap_queries(cube, groups, time_periods, pattern_types, df, config)
        visualize_olap(cube, groups, time_periods, pattern_types, output_dir, config)

    return df, cube, groups, time_periods, pattern_types
