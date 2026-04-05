"""
Shared utilities for output display.
"""

import os
import subprocess


def show_image(filepath):
    """Open a saved PNG automatically, cross-platform."""
    if os.path.exists(filepath):
        import sys
        if sys.platform == "win32":
            os.startfile(filepath)
        elif sys.platform == "darwin":
            subprocess.Popen(['open', filepath],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(['xdg-open', filepath],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def show_csv(df, label="", max_rows=20):
    """Print a DataFrame to terminal so results are visible inline."""
    if df is None or len(df) == 0:
        return
    if label:
        print(f"\n  📋 {label}")
    if len(df) > max_rows:
        print(df.head(max_rows).to_string())
        print(f"  ... ({len(df)} total rows, showing first {max_rows})")
    else:
        print(df.to_string())
