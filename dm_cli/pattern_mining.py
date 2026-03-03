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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder


# ── Prepare Transactions ──────────────────────────────────────

def prepare_transactions(df):
    """
    Convert discretized data into transaction format for Apriori/FP-Growth.
    Each transaction = one day's trading pattern items across stocks.
    """
    print("\nPreparing transactions for pattern mining...")

    # Create items from multiple features
    items_list = []
    for _, row in df.iterrows():
        items = []
        if pd.notna(row.get('Price_Bin')):
            items.append(f"Price_{row['Price_Bin']}")
        if pd.notna(row.get('Volume_Bin')):
            items.append(f"Vol_{row['Volume_Bin']}")
        # Add symbol as item for cross-stock patterns
        items.append(f"Stock_{row['Symbol']}")
        # Add day-of-week pattern
        if pd.notna(row.get('Date')):
            dow = pd.to_datetime(row['Date']).day_name()
            items.append(f"Day_{dow}")
        # Add price direction (did close go up or down from prev close?)
        if pd.notna(row.get('Prev Close')) and pd.notna(row.get('Close')):
            if row['Close'] > row['Prev Close']:
                items.append('Direction_Up')
            else:
                items.append('Direction_Down')
        items_list.append(items)

    # Convert to one-hot encoded DataFrame
    te = TransactionEncoder()
    te_array = te.fit_transform(items_list)
    transaction_df = pd.DataFrame(te_array, columns=te.columns_)

    print(f"  Created {len(transaction_df)} transactions with {len(te.columns_)} items")
    return transaction_df, items_list


# ── Apriori ───────────────────────────────────────────────────

def run_apriori(transaction_df, min_support=0.02):
    """Run Apriori algorithm to find frequent itemsets."""
    print(f"\nRunning Apriori (min_support={min_support})...")

    frequent_items = apriori(transaction_df, min_support=min_support,
                             use_colnames=True, max_len=4)
    frequent_items = frequent_items.sort_values('support', ascending=False)

    print(f"  Found {len(frequent_items)} frequent itemsets")
    print("\n  Top 15 frequent itemsets (Apriori):")
    print(frequent_items.head(15).to_string())

    # Generate association rules
    if len(frequent_items) > 1:
        rules = association_rules(frequent_items, metric='lift', min_threshold=1.0,
                                  num_itemsets=len(frequent_items))
        rules = rules.sort_values('lift', ascending=False)
        print(f"\n  Generated {len(rules)} association rules")
    else:
        rules = pd.DataFrame()

    return frequent_items, rules


# ── FP-Growth ─────────────────────────────────────────────────

def run_fp_growth(transaction_df, min_support=0.02):
    """Run FP-Growth algorithm for comparison with Apriori."""
    print(f"\nRunning FP-Growth (min_support={min_support})...")

    frequent_items = fpgrowth(transaction_df, min_support=min_support,
                              use_colnames=True, max_len=4)
    frequent_items = frequent_items.sort_values('support', ascending=False)

    print(f"  Found {len(frequent_items)} frequent itemsets")
    print("\n  Top 15 frequent itemsets (FP-Growth):")
    print(frequent_items.head(15).to_string())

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
        # Count item frequencies in the projected database
        freq = {}
        for seq in projected_db:
            seen = set()
            for item in seq:
                if item not in seen:
                    freq[item] = freq.get(item, 0) + 1
                    seen.add(item)

        # Extend prefix with each frequent item
        for item, count in freq.items():
            if count >= min_support_count:
                new_prefix = prefix + [item]
                results.append((new_prefix, count))

                # Build projected database for extended prefix
                new_projected = []
                for seq in projected_db:
                    # Find the first occurrence of item and project the suffix
                    for i, s in enumerate(seq):
                        if s == item:
                            suffix = seq[i+1:]
                            if len(suffix) > 0:
                                new_projected.append(suffix)
                            break

                if len(new_projected) > 0:
                    _prefixspan_helper(new_prefix, new_projected)

    _prefixspan_helper([], sequences)
    return results


def run_prefixspan(df, min_support_pct=0.01):
    """
    Run PrefixSpan on daily pattern sequences.
    Sequences = weekly windows of daily patterns for each stock.
    """
    print(f"\nRunning PrefixSpan (min_support={min_support_pct*100}%)...")

    # Build sequences: for each stock, create weekly sequences of patterns
    sequences = []
    for stock in df['Symbol'].unique():
        stock_data = df[df['Symbol'] == stock].sort_values('Date')
        patterns = stock_data['Pattern'].dropna().tolist()

        # Create overlapping weekly windows (5 trading days)
        window_size = 5
        for i in range(0, len(patterns) - window_size + 1, window_size):
            seq = patterns[i:i + window_size]
            sequences.append(seq)

    min_count = max(2, int(len(sequences) * min_support_pct))
    print(f"  Total sequences: {len(sequences)}, min_support_count: {min_count}")

    # Run PrefixSpan
    results = prefixspan(sequences, min_count)

    # Sort by support and filter to multi-item patterns
    results = sorted(results, key=lambda x: x[1], reverse=True)
    multi_item = [(p, c) for p, c in results if len(p) >= 2]

    print(f"  Found {len(results)} sequential patterns total")
    print(f"  Found {len(multi_item)} multi-item sequential patterns")
    print("\n  Top 10 sequential patterns:")
    for pattern, count in multi_item[:10]:
        print(f"    {pattern}  (support_count={count})")

    return results, sequences


# ── Negative Pattern Mining ───────────────────────────────────

def mine_negative_patterns(sequences, frequent_patterns, min_support_pct=0.01):
    """
    Find negative (absent) sequential patterns.
    These are patterns that are expected to occur frequently but are absent,
    indicating anomalous trading behavior.
    """
    print("\nMining negative sequential patterns...")

    # Get all unique items
    all_items = set()
    for seq in sequences:
        all_items.update(seq)
    all_items = sorted(all_items)

    # Get frequent single items
    freq_singles = {}
    for seq in sequences:
        seen = set()
        for item in seq:
            if item not in seen:
                freq_singles[item] = freq_singles.get(item, 0) + 1
                seen.add(item)

    total = len(sequences)
    min_count = max(2, int(total * min_support_pct))

    # Build expected pairs from frequent items
    freq_items = [item for item, cnt in freq_singles.items() if cnt >= min_count]

    # Count actual pair occurrences
    pair_counts = {}
    for seq in sequences:
        seen_pairs = set()
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                pair = (seq[i], seq[j])
                if pair not in seen_pairs:
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
                    seen_pairs.add(pair)

    # Find negative patterns: expected pairs that rarely or never occur
    negative_patterns = []
    for a in freq_items[:10]:  # Limit to top frequent items for efficiency
        for b in freq_items[:10]:
            if a != b:
                pair = (a, b)
                expected_support = (freq_singles[a] / total) * (freq_singles[b] / total)
                actual_support = pair_counts.get(pair, 0) / total

                # Negative pattern: expected support >> actual support
                if expected_support > 0.01 and actual_support < expected_support * 0.5:
                    gap = expected_support - actual_support
                    negative_patterns.append({
                        'Pattern': f"¬({a} → {b})",
                        'Expected_Support': round(expected_support, 4),
                        'Actual_Support': round(actual_support, 4),
                        'Gap': round(gap, 4),
                        'Description': f"'{b}' rarely follows '{a}' — possible anomaly"
                    })

    negative_patterns = sorted(negative_patterns, key=lambda x: x['Gap'], reverse=True)

    print(f"  Found {len(negative_patterns)} negative patterns")
    print("\n  Top 10 Negative Sequential Patterns:")
    for i, np_item in enumerate(negative_patterns[:10]):
        print(f"    {i+1}. {np_item['Pattern']}")
        print(f"       Expected: {np_item['Expected_Support']}, Actual: {np_item['Actual_Support']}, Gap: {np_item['Gap']}")

    return negative_patterns


# ── Pattern Evaluation ────────────────────────────────────────

def evaluate_patterns(rules, output_dir):
    """
    Evaluate association rules using lift and conviction.
    Filter: lift > 1.2, conviction > 1.5
    """
    print("\nEvaluating patterns (lift > 1.2, conviction > 1.5)...")

    if len(rules) == 0:
        print("  No rules to evaluate.")
        return pd.DataFrame()

    # Filter strong rules
    strong_rules = rules[(rules['lift'] > 1.2) & (rules['conviction'] > 1.5)]
    strong_rules = strong_rules.sort_values('lift', ascending=False)

    print(f"  Strong rules (lift>1.2, conviction>1.5): {len(strong_rules)}")
    if len(strong_rules) > 0:
        cols = ['antecedents', 'consequents', 'support', 'confidence', 'lift', 'conviction']
        print(strong_rules[cols].head(10).to_string())

    return strong_rules


def top_patterns_table(frequent_items, negative_patterns, output_dir):
    """Print and save top-10 positive and top-10 negative patterns."""
    print("\n" + "="*50)
    print("  TOP-10 POSITIVE PATTERNS")
    print("="*50)
    top_positive = frequent_items.head(10)
    print(top_positive.to_string())

    print("\n" + "="*50)
    print("  TOP-10 NEGATIVE PATTERNS")
    print("="*50)
    neg_df = pd.DataFrame(negative_patterns[:10])
    if len(neg_df) > 0:
        print(neg_df.to_string())

    # Save to CSV
    top_positive.to_csv(os.path.join(output_dir, 'top_positive_patterns.csv'), index=False)
    if len(neg_df) > 0:
        neg_df.to_csv(os.path.join(output_dir, 'top_negative_patterns.csv'), index=False)
    print("\nSaved pattern tables to outputs/")


# ── Main ──────────────────────────────────────────────────────

def run_pattern_mining(df, output_dir):
    """Run all pattern mining tasks."""
    print("\n" + "="*60)
    print("  PATTERN MINING")
    print("="*60)

    # Prepare transactions
    transaction_df, items_list = prepare_transactions(df)

    # Apriori
    apriori_items, rules = run_apriori(transaction_df, min_support=0.02)

    # FP-Growth
    fp_items = run_fp_growth(transaction_df, min_support=0.02)

    # PrefixSpan (sequential patterns)
    seq_patterns, sequences = run_prefixspan(df, min_support_pct=0.01)

    # Negative patterns
    negative_patterns = mine_negative_patterns(
        sequences,
        seq_patterns,
        min_support_pct=0.01
    )

    # Evaluate
    strong_rules = evaluate_patterns(rules, output_dir)

    # Summary table
    top_patterns_table(apriori_items, negative_patterns, output_dir)

    return apriori_items, rules, seq_patterns, negative_patterns


if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)
    df = pd.read_csv('data/NIFTY50_all.csv', parse_dates=['Date'])
    # Need preprocessing first
    from preprocessing import run_preprocessing
    df, _, _, _, _ = run_preprocessing(df, 'outputs')
    run_pattern_mining(df, 'outputs')
