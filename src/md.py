"""Small helpers that turn DataFrames and dicts into Markdown tables for the docs/ reports."""
import numpy as np
import pandas as pd


def fmt(v, nd=4):
    """Format one cell: floats rounded to nd decimals, everything else as str."""
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "NaN"
        return f"{v:.{nd}f}"
    return str(v)


def df_to_md(df, index=True, nd=4):
    """Render a DataFrame as a GitHub Markdown table (no tabulate dependency)."""
    df = df.copy()
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v, nd) for v in row) + " |")
    return "\n".join(lines)


def rows_to_md(header, rows, nd=4):
    """Render a list of row lists as a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(v, nd) for v in r) + " |")
    return "\n".join(lines)
