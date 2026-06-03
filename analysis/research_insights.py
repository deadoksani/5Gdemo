"""Research-oriented dataset summaries, correlations, and export helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px


IMPORTANT_RELATIONSHIPS = [
    ("sinr", "throughput", "SINR vs Throughput"),
    ("signal_strength", "throughput", "Signal Strength vs Throughput"),
    ("connected_users", "throughput", "Connected Users vs Throughput"),
    ("packet_loss", "latency", "Packet Loss vs Latency"),
    ("jitter", "latency", "Jitter vs Latency"),
    ("latency", "throughput", "Latency vs Throughput"),
]


def dataset_quality_report(dataset: pd.DataFrame) -> pd.DataFrame:
    """Create a thesis-ready table about missing values and datatypes."""
    rows = []
    total_rows = len(dataset)
    for col in dataset.columns:
        missing = int(dataset[col].isna().sum())
        rows.append({
            "Column": col,
            "DataType": str(dataset[col].dtype),
            "MissingValues": missing,
            "MissingPercent": round((missing / total_rows) * 100, 2) if total_rows else 0,
            "UniqueValues": int(dataset[col].nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def numeric_summary(dataset: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics for numeric columns."""
    numeric = dataset.select_dtypes(include=[np.number])
    if numeric.empty:
        return pd.DataFrame()
    return numeric.describe().T.reset_index().rename(columns={"index": "Feature"})


def target_correlation_table(dataset: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Rank numeric features by absolute correlation with a numeric target."""
    numeric = dataset.select_dtypes(include=[np.number])
    if target_col not in numeric.columns:
        return pd.DataFrame()
    corr = numeric.corr()[target_col].drop(labels=[target_col], errors="ignore").dropna()
    return (
        corr.rename("Correlation")
        .reset_index()
        .rename(columns={"index": "Feature"})
        .assign(AbsCorrelation=lambda df: df["Correlation"].abs())
        .sort_values("AbsCorrelation", ascending=False)
    )


def strongest_correlations(dataset: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return strongest absolute pairwise correlations without duplicates."""
    numeric = dataset.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        return pd.DataFrame()

    corr = numeric.corr()
    rows = []
    cols = corr.columns.tolist()
    for i, left in enumerate(cols):
        for right in cols[i + 1:]:
            value = corr.loc[left, right]
            if pd.notna(value):
                rows.append({
                    "FeatureA": left,
                    "FeatureB": right,
                    "Correlation": value,
                    "AbsCorrelation": abs(value),
                    "Direction": "Positive" if value >= 0 else "Negative",
                })
    return pd.DataFrame(rows).sort_values("AbsCorrelation", ascending=False).head(top_n)


def make_relationship_plots(dataset: pd.DataFrame) -> list:
    """Generate important telecom relationship plots when required columns exist."""
    figures = []
    for x_col, y_col, title in IMPORTANT_RELATIONSHIPS:
        if x_col in dataset.columns and y_col in dataset.columns:
            fig = px.scatter(
                dataset,
                x=x_col,
                y=y_col,
                trendline="ols",
                title=title,
                opacity=0.65,
            )
            figures.append((title, fig))
    return figures


def classification_distribution(dataset: pd.DataFrame, target_col: str):
    """Create a class distribution chart for categorical or low-cardinality targets."""
    if target_col not in dataset.columns:
        return None
    counts = dataset[target_col].value_counts().reset_index()
    counts.columns = [target_col, "Count"]
    return px.bar(counts, x=target_col, y="Count", title=f"{target_col} Distribution", text_auto=True)
