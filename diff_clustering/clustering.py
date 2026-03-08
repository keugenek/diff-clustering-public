"""Spherical k-means clustering and validation metrics."""

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import normalize

from diff_clustering.config import K_RANGE


def l2_normalize(X: np.ndarray) -> np.ndarray:
    """L2-normalize rows to the unit sphere.

    On the unit sphere, ||v1 - v2||^2 = 2(1 - cos(v1, v2)),
    so standard k-means (Lloyd's) correctly minimizes cosine dissimilarity.
    Reference: Dhillon & Modha 2001.
    """
    return normalize(X, norm="l2", axis=1)


def spherical_kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run spherical k-means: L2-normalize then standard k-means.

    Returns:
        labels: Cluster assignments for each sample.
        centroids: Cluster centroids (on the unit sphere).
    """
    X_norm = l2_normalize(X)

    km = KMeans(
        n_clusters=k,
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
    )
    labels = km.fit_predict(X_norm)

    # Re-normalize centroids to unit sphere
    centroids = l2_normalize(km.cluster_centers_)

    return labels, centroids


def compute_purity(cluster_labels: np.ndarray, ground_truth: np.ndarray) -> float:
    """Compute clustering purity against ground truth labels.

    Purity = (1/N) * sum_k max_j |c_k ∩ t_j|
    where c_k is cluster k and t_j is ground truth class j.
    """
    n = len(cluster_labels)
    if n == 0:
        return 0.0

    purity_sum = 0
    for k in np.unique(cluster_labels):
        mask = cluster_labels == k
        gt_in_cluster = ground_truth[mask]
        if len(gt_in_cluster) > 0:
            _, counts = np.unique(gt_in_cluster, return_counts=True)
            purity_sum += counts.max()

    return purity_sum / n


def compute_entropy(cluster_labels: np.ndarray, ground_truth: np.ndarray) -> float:
    """Compute weighted average entropy of clusters.

    Lower entropy = purer clusters.
    """
    n = len(cluster_labels)
    if n == 0:
        return 0.0

    total_entropy = 0.0
    for k in np.unique(cluster_labels):
        mask = cluster_labels == k
        gt_in_cluster = ground_truth[mask]
        cluster_size = mask.sum()

        _, counts = np.unique(gt_in_cluster, return_counts=True)
        probs = counts / counts.sum()
        cluster_entropy = scipy_entropy(probs, base=2)

        total_entropy += (cluster_size / n) * cluster_entropy

    return total_entropy


def find_optimal_k(
    X: np.ndarray,
    k_range: range | None = None,
    random_state: int = 42,
) -> dict:
    """Find optimal k by silhouette score over k_range.

    Returns dict with 'scores' (k→silhouette), 'best_k', 'best_score'.
    """
    if k_range is None:
        k_range = K_RANGE

    X_norm = l2_normalize(X)
    scores = {}

    for k in k_range:
        if k >= len(X_norm):
            continue
        labels, _ = spherical_kmeans(X, k, random_state=random_state)
        score = silhouette_score(X_norm, labels)
        scores[k] = score

    if not scores:
        return {"scores": {}, "best_k": 0, "best_score": 0.0}

    best_k = max(scores, key=scores.get)
    return {
        "scores": scores,
        "best_k": best_k,
        "best_score": scores[best_k],
    }


def validate_clustering(
    cluster_labels: np.ndarray,
    ground_truth: np.ndarray,
    X_norm: np.ndarray | None = None,
) -> dict:
    """Compute full validation metrics for a clustering result.

    Returns dict with purity, entropy, ARI, NMI, and optionally silhouette.
    """
    result = {
        "purity": compute_purity(cluster_labels, ground_truth),
        "entropy": compute_entropy(cluster_labels, ground_truth),
        "ari": adjusted_rand_score(ground_truth, cluster_labels),
        "nmi": normalized_mutual_info_score(ground_truth, cluster_labels),
    }

    if X_norm is not None and len(np.unique(cluster_labels)) > 1:
        result["silhouette"] = silhouette_score(X_norm, cluster_labels)

    return result
