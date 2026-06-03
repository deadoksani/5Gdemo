"""Correlation plotting utilities for numeric network features."""

import numpy as np
import plotly.express as px


def render_correlation_heatmap(dataset):
    numeric_dataset = dataset.select_dtypes(include=[np.number])
    if numeric_dataset.empty:
        return None

    corr_matrix = numeric_dataset.corr()
    return px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap",
    )
