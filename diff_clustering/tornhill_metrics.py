"""Tornhill-inspired structural metrics — added only where Step 3 shows gaps.

These metrics complement Wave 1 features with deeper structural analysis.
Implementation is deferred: each function is a skeleton to be filled after
run_event_validation.py results reveal which gaps exist.

If Wave 1 already captures the signal, skip the corresponding metric here.
"""

from collections import defaultdict

import numpy as np
import pandas as pd


def temporal_coupling(df: pd.DataFrame, window_days: int = 30) -> pd.DataFrame:
    """Co-change frequency of file pairs across a sliding window.

    For each commit, records which files changed together.
    Returns a DataFrame of (file_a, file_b, co_change_count, coupling_strength).

    Coupling strength = co_changes / max(changes_a, changes_b).
    High coupling between unrelated modules suggests hidden dependencies.

    Args:
        df: DataFrame with 'file_paths' (list), 'timestamp' columns per commit.
        window_days: Sliding window size for grouping co-changes.
    """
    if "file_paths" not in df.columns:
        return pd.DataFrame(columns=["file_a", "file_b", "co_change_count", "coupling_strength"])

    # Count per-file changes and co-changes
    file_counts = defaultdict(int)
    pair_counts = defaultdict(int)

    for _, row in df.iterrows():
        files = row["file_paths"]
        if not isinstance(files, list) or len(files) < 2:
            continue

        for f in files:
            file_counts[f] += 1

        # All unique pairs (order-independent)
        sorted_files = sorted(set(files))
        for i in range(len(sorted_files)):
            for j in range(i + 1, len(sorted_files)):
                pair_counts[(sorted_files[i], sorted_files[j])] += 1

    # Build result
    rows = []
    for (fa, fb), count in pair_counts.items():
        if count < 3:  # Minimum co-change threshold
            continue
        max_individual = max(file_counts[fa], file_counts[fb])
        strength = count / max_individual if max_individual > 0 else 0

        rows.append({
            "file_a": fa,
            "file_b": fb,
            "co_change_count": count,
            "coupling_strength": round(strength, 4),
        })

    result = pd.DataFrame(rows)
    if len(result) > 0:
        result = result.sort_values("coupling_strength", ascending=False)
    return result


def hotspot_score(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative change frequency per file, attached to each commit.

    A "hotspot" is a file with disproportionately high change frequency.
    Returns per-file metrics: change_count, total_churn, hotspot_score.

    Hotspot score = change_count × log(total_churn + 1), inspired by
    Tornhill's complexity trend × change frequency.
    """
    if "file_paths" not in df.columns:
        return pd.DataFrame(columns=["file", "change_count", "total_churn", "hotspot_score"])

    file_stats = defaultdict(lambda: {"count": 0, "churn": 0})

    for _, row in df.iterrows():
        files = row["file_paths"]
        churn = row.get("total_churn", row.get("lines_added", 0) + row.get("lines_deleted", 0))

        if not isinstance(files, list):
            continue

        per_file_churn = churn / len(files) if len(files) > 0 else 0
        for f in files:
            file_stats[f]["count"] += 1
            file_stats[f]["churn"] += per_file_churn

    rows = []
    for filepath, s in file_stats.items():
        score = s["count"] * np.log1p(s["churn"])
        rows.append({
            "file": filepath,
            "change_count": s["count"],
            "total_churn": round(s["churn"], 1),
            "hotspot_score": round(score, 2),
        })

    result = pd.DataFrame(rows)
    if len(result) > 0:
        result = result.sort_values("hotspot_score", ascending=False)
    return result


def knowledge_concentration(df: pd.DataFrame) -> pd.DataFrame:
    """Gini coefficient of author contributions per file (bus factor proxy).

    High concentration (Gini → 1) means a single author dominates the file.
    Returns per-file metrics: n_authors, gini, dominant_author_fraction.
    """
    if "file_paths" not in df.columns or "author_email" not in df.columns:
        return pd.DataFrame(columns=["file", "n_authors", "gini", "dominant_fraction"])

    file_authors = defaultdict(lambda: defaultdict(int))

    for _, row in df.iterrows():
        files = row["file_paths"]
        author = row["author_email"]

        if not isinstance(files, list):
            continue

        for f in files:
            file_authors[f][author] += 1

    rows = []
    for filepath, authors in file_authors.items():
        if len(authors) < 2:
            # Single author = maximum concentration
            total = sum(authors.values())
            rows.append({
                "file": filepath,
                "n_authors": len(authors),
                "gini": 1.0,
                "dominant_fraction": 1.0,
                "total_commits": total,
            })
            continue

        counts = np.array(sorted(authors.values()))
        total = counts.sum()

        # Gini coefficient
        n = len(counts)
        index = np.arange(1, n + 1)
        gini = (2 * np.sum(index * counts) / (n * total) - (n + 1) / n)
        gini = max(0, min(1, gini))

        dominant = counts.max() / total

        rows.append({
            "file": filepath,
            "n_authors": len(authors),
            "gini": round(gini, 4),
            "dominant_fraction": round(dominant, 4),
            "total_commits": total,
        })

    result = pd.DataFrame(rows)
    if len(result) > 0:
        result = result.sort_values("gini", ascending=False)
    return result


def churn_trend(df: pd.DataFrame, min_changes: int = 5) -> pd.DataFrame:
    """Per-file churn acceleration: is each file being changed more or less over time?

    Computes Spearman correlation between time and churn per file.
    Positive rho = accelerating churn (growing complexity debt).
    Negative rho = stabilizing.

    Args:
        min_changes: Minimum number of commits touching a file to compute trend.
    """
    if "file_paths" not in df.columns or "timestamp" not in df.columns:
        return pd.DataFrame(columns=["file", "n_changes", "spearman_rho", "p_value", "trend"])

    file_timeline = defaultdict(list)

    for _, row in df.iterrows():
        files = row["file_paths"]
        ts = row["timestamp"]
        churn = row.get("total_churn", row.get("lines_added", 0) + row.get("lines_deleted", 0))

        if not isinstance(files, list):
            continue

        per_file = churn / len(files) if len(files) > 0 else 0
        for f in files:
            file_timeline[f].append((ts, per_file))

    rows = []
    for filepath, timeline in file_timeline.items():
        if len(timeline) < min_changes:
            continue

        timeline.sort()
        times = np.array([t for t, _ in timeline])
        churns = np.array([c for _, c in timeline])

        from scipy import stats
        rho, p = stats.spearmanr(times, churns)

        if np.isnan(rho):
            continue

        trend = "accelerating" if rho > 0.3 and p < 0.05 else \
                "decelerating" if rho < -0.3 and p < 0.05 else "stable"

        rows.append({
            "file": filepath,
            "n_changes": len(timeline),
            "spearman_rho": round(rho, 4),
            "p_value": round(p, 6),
            "trend": trend,
        })

    result = pd.DataFrame(rows)
    if len(result) > 0:
        result = result.sort_values("spearman_rho", ascending=False)
    return result
