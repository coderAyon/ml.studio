"""Additional Explore plots and their evidence tables."""
import numpy as np
from matplotlib.figure import Figure

CHARTS = {
    "line": "Line chart", "area": "Area chart", "density": "Density plot",
    "violin": "Violin plot", "pca": "PCA projection",
}


def measurement_chart(frame, kind, columns, titles, color, opacity):
    from .jobs import checkpoint
    figure = Figure(figsize=(10, 4.7), layout="constrained")
    axis = figure.subplots()
    matrix = frame[columns].to_numpy(dtype=float, na_value=np.nan)
    positions = np.flatnonzero(np.isfinite(matrix).all(axis=1))
    values = matrix[positions]
    if not len(values):
        raise ValueError("The selected columns have no complete finite records.")
    notes = []
    insights = []
    if kind == "pca":
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        if len(columns) < 2 or len(values) < 3 or not np.any(np.ptp(values, axis=0) > 0):
            raise ValueError("PCA needs at least two measurements, three complete rows and variation.")
        if len(values) * len(columns) > 1_000_000:
            raise ValueError("Choose fewer columns for the PCA projection.")
        pca = PCA(n_components=2, svd_solver="full")
        coordinates = pca.fit_transform(StandardScaler().fit_transform(values))
        order = _sample_positions(len(values), 5000)
        plotted = coordinates[order]
        axis.scatter(*plotted.T, color=color, alpha=opacity, s=19)
        for i, ratio in enumerate(pca.explained_variance_ratio_):
            (axis.set_xlabel if i == 0 else axis.set_ylabel)(f"PC{i + 1} · {ratio:.1%} variance")
        columns_out = ["Active row", "PC1", "PC2"]
        records = [[int(positions[i])+1, *coordinates[i].tolist()] for i in order]
        insights = [f"First two components explain {pca.explained_variance_ratio_.sum():.1%} of standardized variance."]
        notes = [f"PCA was fitted on all {len(values):,} complete finite rows. The plot and table show {len(order):,} points."]
    else:
        if len(columns) != 1:
            raise ValueError("Choose one measurement.")
        series = values[:, 0]
        if kind in {"line", "area"}:
            order = _sample_positions(len(series), 5000)
            rows = positions[order] + 1
            plotted = series[order]
            if kind == "line":
                axis.plot(rows, plotted, color=color, alpha=opacity)
            else:
                axis.fill_between(rows, plotted, color=color, alpha=opacity)
            axis.set_xlabel("Active row")
            axis.set_ylabel(columns[0])
            columns_out = ["Active row", columns[0]]
            records = [[int(row), float(value)] for row,value in zip(rows,plotted)]
            notes = [f"Active row order. Showing {len(order):,} of {len(series):,} finite measurements."]
        else:
            from scipy.stats import gaussian_kde
            if len(series) < 2 or series.min() == series.max():
                raise ValueError("Density and violin plots need at least two distinct finite values.")
            # Use a deterministic random sample for density, so sorted inputs do not bias the sample.
            subset = series if len(series) <= 5000 else np.random.default_rng(42).choice(series,5000,replace=False)
            checkpoint()
            grid = np.linspace(float(subset.min()), float(subset.max()), 200)
            density = gaussian_kde(subset)(grid)
            if kind == "density":
                axis.plot(grid, density, color=color)
                axis.fill_between(grid, density, color=color, alpha=opacity)
                axis.set_ylabel("Estimated density")
            else:
                axis.fill_between(grid, -density, density, color=color, alpha=opacity)
                axis.axvline(float(np.median(series)), color=color, linestyle="--", label="Median")
                axis.legend()
                axis.set_ylabel("Mirrored density")
            axis.set_xlabel(columns[0])
            columns_out = [columns[0], "Estimated density"]
            records = [[float(x),float(y)] for x,y in zip(grid,density)]
            notes = [f"Gaussian kernel density from {len(subset):,} of {len(series):,} finite measurements."]
            insights = [f"Median: {np.median(series):,.4g}."]
    if titles["xlabel"]:
        axis.set_xlabel(titles["xlabel"])
    if titles["ylabel"]:
        axis.set_ylabel(titles["ylabel"])
    return ({"columns":columns_out,"index":list(range(len(records))),"data":records}, figure, axis, notes, insights)


def _sample_positions(count, budget):
    return np.linspace(0, count - 1, min(count, budget), dtype=int)
