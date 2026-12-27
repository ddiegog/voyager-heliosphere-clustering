"""Fit and evaluate the clustering models of Phase 5.

Every ``fit_*`` function takes an already scaled matrix and returns one integer
label per row. Clusters are numbered by size (0 is the largest), so colours and
tables stay comparable between runs. DBSCAN noise keeps the label ``-1``.

Region labels appear only in :func:`evaluate`, and only for ARI, NMI and the
contingency table. They are never used to fit a model or choose a setting.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

RANDOM_STATE = 42
NOISE = -1


class Evaluation(NamedTuple):
    metrics: dict[str, float]
    contingency: pd.DataFrame   # clusters (rows) x true regions (columns)


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Renumber clusters so that 0 is the largest. Noise stays ``-1``."""
    labels = np.asarray(labels)
    sizes = pd.Series(labels[labels != NOISE]).value_counts()
    mapping = {old: new for new, old in enumerate(sizes.index)}
    return np.array([mapping.get(label, NOISE) for label in labels])


def fit_kmeans(X_scaled, k: int, random_state: int = RANDOM_STATE, n_init: int = 20):
    """K-Means with k-means++ starts. Return ``(labels, model)``."""
    model = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=random_state)
    return relabel_by_size(model.fit_predict(X_scaled)), model


def fit_gmm(X_scaled, k: int, covariance_type: str = "full",
            random_state: int = RANDOM_STATE, n_init: int = 5):
    """Gaussian mixture. Return ``(labels, model)``.

    ``model.bic(X_scaled)``, ``model.aic(X_scaled)`` and
    ``model.predict_proba(X_scaled)`` are available on the returned model.
    """
    model = GaussianMixture(n_components=k, covariance_type=covariance_type,
                            n_init=n_init, max_iter=500, random_state=random_state)
    return relabel_by_size(model.fit_predict(X_scaled)), model


def fit_dbscan(X_scaled, eps: float, min_samples: int):
    """DBSCAN. Return ``(labels, model)``; noise points are labelled ``-1``."""
    model = DBSCAN(eps=eps, min_samples=min_samples)
    return relabel_by_size(model.fit_predict(X_scaled)), model


def k_distances(X_scaled, k: int) -> np.ndarray:
    """Sorted distance from each point to its k-th neighbour, itself included.

    Counting the point itself matches DBSCAN's ``min_samples``: a point is a
    core point exactly when this distance (with k = min_samples) is <= eps.
    """
    distances, _ = NearestNeighbors(n_neighbors=k).fit(X_scaled).kneighbors(X_scaled)
    return np.sort(distances[:, -1])


def knee_index(values) -> int:
    """Index of the elbow of a monotonic curve.

    Both axes are rescaled to 0-1 and the point farthest from the straight line
    joining the two ends is returned (the idea behind the "kneedle" method).
    """
    y = np.asarray(values, dtype=float)
    x = np.linspace(0, 1, len(y))
    y = (y - y[0]) / (y[-1] - y[0])
    return int(np.argmax(np.abs(y - x)))


def internal_metrics(labels, X_scaled) -> dict[str, float]:
    """Silhouette, Davies-Bouldin and Calinski-Harabasz, without noise points.

    All three need at least two clusters; otherwise they are NaN.
    """
    labels = np.asarray(labels)
    keep = labels != NOISE
    n_clusters = len(np.unique(labels[keep]))
    if not 2 <= n_clusters < keep.sum():
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    X, y = np.asarray(X_scaled)[keep], labels[keep]
    return {
        "silhouette": silhouette_score(X, y),                # higher is better
        "davies_bouldin": davies_bouldin_score(X, y),        # lower is better
        "calinski_harabasz": calinski_harabasz_score(X, y),  # higher is better
    }


def evaluate(labels, X_scaled, regions) -> Evaluation:
    """Internal metrics, agreement with the true regions and contingency table.

    Noise is left out of the internal metrics. ARI, NMI and the contingency
    table use every day, with noise counted as one extra group, so a model
    cannot improve its score by refusing to label difficult days.
    """
    labels = np.asarray(labels)
    regions = pd.Series(np.asarray(regions), name="region")
    metrics = {
        "n_clusters": len(np.unique(labels[labels != NOISE])),
        "noise_pct": 100 * np.mean(labels == NOISE),
        **internal_metrics(labels, X_scaled),
        "ARI": adjusted_rand_score(regions, labels),
        "NMI": normalized_mutual_info_score(regions, labels),
    }
    contingency = pd.crosstab(pd.Series(labels, name="cluster"), regions)
    order = [r for r in ("solar_wind", "heliosheath", "interstellar") if r in contingency]
    return Evaluation(metrics, contingency[order].rename(index={NOISE: "noise"}))
