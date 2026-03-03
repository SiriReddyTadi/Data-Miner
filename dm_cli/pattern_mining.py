"""
Pattern Mining
===============
- Apriori and FP-Growth for frequent itemsets
- PrefixSpan for sequential pattern mining (from scratch)
- Negative sequential pattern mining
- Pattern evaluation: support, confidence, lift, conviction
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
from dm_cli.utils import show_csv


# ── Prepare Transactions ──────────────────────────────────────

def prepare_transactions(df, config):
    """
    Convert discretized data into transaction format for Apriori/FP-Growth.
    Each transaction = one row's pattern items across discretized + categorical columns.
    """
    print("\nPreparing transactions for pattern mining...")
    group_col = config.get('group_col')
    numeric_cols = config.get('numeric_cols', [])

    # Collect item columns (bins, direction, day, group)
    item_cols = []
    for col in numeric_cols:
        bin_col = f'{col}_Bin'
        if bin_col in df.columns:
            item_cols.append(bin_col)

    if 'Direction' in df.columns:
        item_cols.append('Direction')
    if 'Day' in df.columns:
        item_cols.append('Day')
    if group_col and group_col in df.columns:
        item_cols.append(group_col)

    if not item_cols:
        print("  No discretized columns found. Run preprocessing first.")
        return None, None

    # Build transactions
    transactions = []
    for _, row in df[item_cols].dropna().iterrows():
        tx = []
        for col in item_cols:
            val = str(row[col])
            if col == group_col:
                tx.append(f'{group_col}_{val}')
            elif '_Bin' in col:
                base = col.replace('_Bin', '')
                tx.append(f'{base}_{val}')
            else:
                tx.append(f'{col}_{val}')
        transactions.append(tx)

    print(f"  Created {len(transactions)} transactions with "
          f"{len(set(item for tx in transactions for item in tx))} items")

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    tx_df = pd.DataFrame(te_array, columns=te.columns_)

    return tx_df, transactions


# ── Apriori ───────────────────────────────────────────────────

def run_apriori(transaction_df, min_support=0.02):
    """Run Apriori algorithm to find frequent itemsets."""
    print(f"\nRunning Apriori (min_support={min_support})...")
    frequent_items = apriori(transaction_df, min_support=min_support,
                             use_colnames=True)
    print(f"  Found {len(frequent_items)} frequent itemsets")

    print(f"\n  Top 15 frequent itemsets (Apriori):")
    top = frequent_items.nlargest(15, 'support')
    print(top.to_string())

    # Generate association rules
    if len(frequent_items) > 0:
        rules = association_rules(frequent_items, metric='confidence',
                                  min_threshold=0.3, num_itemsets=len(frequent_items))
        print(f"\n  Generated {len(rules)} association rules")
    else:
        rules = pd.DataFrame()

    return frequent_items, rules


# ── FP-Growth ─────────────────────────────────────────────────

def run_fp_growth(transaction_df, min_support=0.02):
    """Run FP-Growth algorithm for comparison with Apriori."""
    print(f"\nRunning FP-Growth (min_support={min_support})...")
    frequent_items = fpgrowth(transaction_df, min_support=min_support,
                              use_colnames=True)
    print(f"  Found {len(frequent_items)} frequent itemsets")

    print(f"\n  Top 15 frequent itemsets (FP-Growth):")
    top = frequent_items.nlargest(15, 'support')
    print(top.to_string())

    return frequent_items


# ── PrefixSpan (from scratch) ─────────────────────────────────

def prefixspan(sequences, min_support_count):
    """
    PrefixSpan algorithm for sequential pattern mining (implemented from scratch).

    Parameters:
        sequences: list of sequences, where each sequence is a list of items
        min_support_count: minimum number of sequences that must contain the pattern

    Returns:
        list of (pattern, support_count) tuples
    """
    results = []

    def _prefixspan_helper(prefix, projected_db):
        # Count items in projected database
        item_counts = {}
        for seq in projected_db:
            seen = set()
            for item in seq:
                if item not in seen:
                    item_counts[item] = item_counts.get(item, 0) + 1
                    seen.add(item)

        for item, count in item_counts.items():
            if count >= min_support_count:
                new_prefix = prefix + [item]
                results.append((new_prefix, count))

                # Build new projected database
                new_projected = []
                for seq in projected_db:
                    for i, s_item in enumerate(seq):
                        if s_item == item:
                            suffix = seq[i+1:]
                            if suffix:
                                new_projected.append(suffix)
                            break

                if new_projected:
                    _prefixspan_helper(new_prefix, new_projected)

    _prefixspan_helper([], sequences)
    return results


def run_prefixspan(df, config, min_support_pct=0.01):
    """
    Run PrefixSpan on pattern sequences.
    Sequences = sliding windows of patterns for each group.
    """
    group_col = config.get('group_col')

    if 'Pattern' not in df.columns:
        print("  No Pattern column found. Run preprocessing first.")
        return [], []

    print(f"\nRunning PrefixSpan (min_support={min_support_pct*100}%)...")

    # Build sequences: each group's pattern series, windowed into weekly chunks
    sequences = []
    if group_col and group_col in df.columns:
        for grp, grp_df in df.groupby(group_col):
            patterns = grp_df['Pattern'].dropna().tolist()
            # Window size of 5
            for i in range(0, len(patterns) - 4, 5):
                seq = patterns[i:i+5]
                if len(seq) >= 2:
                    sequences.append(seq)
    else:
        patterns = df['Pattern'].dropna().tolist()
        for i in range(0, len(patterns) - 4, 5):
            seq = patterns[i:i+5]
            if len(seq) >= 2:
                sequences.append(seq)

    min_support_count = max(1, int(len(sequences) * min_support_pct))
    print(f"  Total sequences: {len(sequences)}, min_support_count: {min_support_count}")

    results = prefixspan(sequences, min_support_count)
    multi_item = [p for p, c in results if len(p) >= 2]
    print(f"  Found {len(results)} sequential patterns total")
    print(f"  Found {len(multi_item)} multi-item sequential patterns")

    # Show top 10
    sorted_results = sorted(results, key=lambda x: x[1], reverse=True)
    print(f"\n  Top 10 sequential patterns:")
    for pat, count in sorted_results[:10]:
        print(f"    {pat}  (support_count={count})")

    return results, sequences


# ── Negative Pattern Mining ───────────────────────────────────

def mine_negative_patterns(sequences, frequent_patterns, min_support_pct=0.01):
    """
    Find negative (absent) sequential patterns.
    These are patterns that are expected to occur frequently but are absent,
    indicating anomalous behavior.
    """
    print("\nMining negative sequential patterns...")

    # Get unique items from the sequences
    all_items = set()
    for seq in sequences:
        all_items.update(seq)

    # Get single-item frequencies
    item_freq = {}
    for seq in sequences:
        seen = set()
        for item in seq:
            if item not in seen:
                item_freq[item] = item_freq.get(item, 0) + 1
                seen.add(item)

    total = len(sequences)
    if total == 0:
        return []

    # Get pair frequencies
    pair_freq = {}
    for seq in sequences:
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i+1])
            pair_freq[pair] = pair_freq.get(pair, 0) + 1

    # Find negative patterns: pairs where expected frequency >> actual frequency
    negative_patterns = []
    for a in all_items:
        for b in all_items:
            if a == b:
                continue
            # Expected: P(A) * P(B)
            p_a = item_freq.get(a, 0) / total
            p_b = item_freq.get(b, 0) / total
            expected = p_a * p_b

            # Actual sequential probability
            actual = pair_freq.get((a, b), 0) / total

            gap = expected - actual
            if gap > min_support_pct and expected > min_support_pct:
                negative_patterns.append({
                    'Pattern': f'¬({a} → {b})',
                    'Expected_Support': round(expected, 4),
                    'Actual_Support': round(actual, 4),
                    'Gap': round(gap, 4),
                    'Description': f"'{b}' rarely follows '{a}' — possible anomaly"
                })

    negative_patterns.sort(key=lambda x: x['Gap'], reverse=True)
    print(f"  Found {len(negative_patterns)} negative patterns")

    # Print top 10
    print(f"\n  Top 10 Negative Sequential Patterns:")
    for i, pat in enumerate(negative_patterns[:10], 1):
        print(f"    {i}. {pat['Pattern']}")
        print(f"       Expected: {pat['Expected_Support']}, "
              f"Actual: {pat['Actual_Support']}, Gap: {pat['Gap']}")

    return negative_patterns


# ── Pattern Evaluation ────────────────────────────────────────

def evaluate_patterns(rules, output_dir):
    """
    Evaluate association rules using lift and conviction.
    Filter: lift > 1.2, conviction > 1.5
    """
    if rules is None or len(rules) == 0:
        print("\n  No rules to evaluate.")
        return

    print("\nEvaluating patterns (lift > 1.2, conviction > 1.5)...")
    strong = rules[(rules['lift'] > 1.2) & (rules['conviction'] > 1.5)]
    print(f"  Strong rules (lift>1.2, conviction>1.5): {len(strong)}")
    if len(strong) > 0:
        print(strong.head(10).to_string())


def top_patterns_table(frequent_items, negative_patterns, output_dir):
    """Print and save top-10 positive and top-10 negative patterns."""
    print("\n" + "=" * 50)
    print("  TOP-10 POSITIVE PATTERNS")
    print("=" * 50)
    if frequent_items is not None and len(frequent_items) > 0:
        top_pos = frequent_items.nlargest(10, 'support')
        print(top_pos.to_string())
        top_pos.to_csv(os.path.join(output_dir, 'top_positive_patterns.csv'), index=False)

    print("\n" + "=" * 50)
    print("  TOP-10 NEGATIVE PATTERNS")
    print("=" * 50)
    if negative_patterns:
        neg_df = pd.DataFrame(negative_patterns[:10])
        print(neg_df.to_string())
        pd.DataFrame(negative_patterns).to_csv(
            os.path.join(output_dir, 'top_negative_patterns.csv'), index=False)

    print("\nSaved pattern tables to outputs/")


# ── Main ──────────────────────────────────────────────────────

def run_pattern_mining(df, output_dir, config):
    """Run all pattern mining tasks."""
    print("\n" + "="*60)
    print("  PATTERN MINING")
    print("="*60)

    # Prepare transactions
    tx_df, transactions = prepare_transactions(df, config)
    if tx_df is None:
        return [], pd.DataFrame(), [], []

    # Apriori
    apriori_items, rules = run_apriori(tx_df, 0.02)

    # FP-Growth
    fp_items = run_fp_growth(tx_df, 0.02)

    # PrefixSpan
    seq_patterns, sequences = run_prefixspan(df, config, 0.01)

    # Negative patterns
    neg_patterns = mine_negative_patterns(sequences, seq_patterns, 0.01)

    # Evaluate rules
    evaluate_patterns(rules, output_dir)

    # Summary tables
    top_patterns_table(apriori_items, neg_patterns, output_dir)

    return apriori_items, rules, seq_patterns, neg_patterns
