#!/usr/bin/env python3
"""
Evidence-Based Structural Analysis of 59 Open-Source Repositories
=================================================================

This script performs unbiased, data-driven analysis of commit structure patterns
across 59 repos. It deliberately avoids predefined notions of "good" or "bad"
code quality and instead discovers natural patterns from the data.

Key analyses:
1. Distributional signatures — capture the full shape of each repo's commits
2. Cosine similarity on distributional signatures — compare repos properly
3. Co-occurrence lift analysis — which features co-occur within commits
4. Correlation structure per repo — feature interdependencies
5. Temporal evolution — how signatures drift over time
6. Natural clustering — find repo groups without quality labels

Usage:
    .venv/bin/python run_evidence_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from itertools import combinations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize, StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent / "data" / "large_scale" / "all_repos_wave1.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "data" / "large_scale" / "evidence"
FIGURES_DIR = Path(__file__).resolve().parent / "paper" / "figures"

WAVE1_FEATURES = [
    "total_churn", "files_changed", "add_delete_ratio", "ext_count",
    "max_file_churn", "file_churn_gini", "test_ratio", "cross_boundary",
]

# Feature pairs for co-occurrence lift analysis
# We binarize features at median to compute co-occurrence
BINARY_PAIRS = list(combinations(WAVE1_FEATURES, 2))

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    print("[1] Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"    {len(df):,} commits, {df['repo'].nunique()} repos")
    return df


# ---------------------------------------------------------------------------
# 2. Distributional Signatures
# ---------------------------------------------------------------------------
def compute_distributional_signatures(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each repo, compute distributional statistics (not just means):
    - percentiles (10, 25, 50, 75, 90)
    - skewness, kurtosis
    - coefficient of variation
    - interquartile range

    This captures the SHAPE of distributions, not just central tendency.
    """
    print("[2] Computing distributional signatures...")
    records = []
    for repo, g in df.groupby("repo"):
        lang = g["language"].iloc[0]
        rec = {"repo": repo, "language": lang, "n_commits": len(g)}
        for feat in WAVE1_FEATURES:
            vals = g[feat].dropna()
            if len(vals) < 10:
                continue
            rec[f"{feat}_p10"] = vals.quantile(0.10)
            rec[f"{feat}_p25"] = vals.quantile(0.25)
            rec[f"{feat}_p50"] = vals.quantile(0.50)
            rec[f"{feat}_p75"] = vals.quantile(0.75)
            rec[f"{feat}_p90"] = vals.quantile(0.90)
            rec[f"{feat}_skew"] = vals.skew()
            rec[f"{feat}_kurt"] = vals.kurtosis()
            rec[f"{feat}_cv"] = vals.std() / vals.mean() if vals.mean() > 0 else 0
            rec[f"{feat}_iqr"] = vals.quantile(0.75) - vals.quantile(0.25)
        records.append(rec)
    sig_df = pd.DataFrame(records).set_index("repo")
    print(f"    {len(sig_df)} repos × {sig_df.shape[1]} features")
    return sig_df


# ---------------------------------------------------------------------------
# 3. Cosine Similarity Between Repos
# ---------------------------------------------------------------------------
def compute_repo_cosine_similarity(sig_df: pd.DataFrame) -> pd.DataFrame:
    """
    Cosine similarity on distributional signatures, NOT centroids.
    This addresses the bias where centroids are all ~0.95 similar.
    """
    print("[3] Computing cosine similarity on distributional signatures...")
    num_cols = sig_df.select_dtypes(include=[np.number]).columns.tolist()
    # Remove n_commits from feature set
    num_cols = [c for c in num_cols if c != "n_commits"]
    X = sig_df[num_cols].fillna(0).values

    # L2 normalize to unit sphere
    X_norm = normalize(X, norm="l2", axis=1)

    # Cosine similarity matrix
    cos_sim = X_norm @ X_norm.T
    repos = sig_df.index.tolist()
    cos_df = pd.DataFrame(cos_sim, index=repos, columns=repos)

    # Summary stats
    triu = cos_sim[np.triu_indices_from(cos_sim, k=1)]
    print(f"    Cosine similarity: mean={triu.mean():.3f}, "
          f"std={triu.std():.3f}, min={triu.min():.3f}, max={triu.max():.3f}")
    return cos_df


# ---------------------------------------------------------------------------
# 4. Co-occurrence Lift Analysis
# ---------------------------------------------------------------------------
def compute_cooccurrence_lifts(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each repo, binarize features at REPO-SPECIFIC medians (not global),
    then compute lift = P(A∩B) / (P(A) × P(B)) for all feature pairs.

    Lift > 1 means features co-occur more than expected by chance.
    Lift < 1 means features are anti-correlated.
    """
    print("[4] Computing co-occurrence lifts...")

    # Global lift (all commits pooled)
    global_lifts = {}
    for f1, f2 in BINARY_PAIRS:
        med1 = df[f1].median()
        med2 = df[f2].median()
        hi1 = df[f1] > med1
        hi2 = df[f2] > med2
        p_both = (hi1 & hi2).mean()
        p1 = hi1.mean()
        p2 = hi2.mean()
        denom = p1 * p2
        lift = p_both / denom if denom > 0.001 else 1.0
        global_lifts[f"{f1}+{f2}"] = lift

    print(f"    Global co-occurrence: {len(global_lifts)} pairs")
    top5 = sorted(global_lifts.items(), key=lambda x: abs(x[1] - 1), reverse=True)[:5]
    for pair, l in top5:
        print(f"      {pair}: {l:.3f}x")

    # Per-repo lift signatures
    repo_lifts = []
    for repo, g in df.groupby("repo"):
        rec = {"repo": repo, "language": g["language"].iloc[0]}
        for f1, f2 in BINARY_PAIRS:
            med1 = g[f1].median()  # repo-specific median
            med2 = g[f2].median()
            hi1 = g[f1] > med1
            hi2 = g[f2] > med2
            p_both = (hi1 & hi2).mean()
            p1 = hi1.mean()
            p2 = hi2.mean()
            denom = p1 * p2
            lift = p_both / denom if denom > 0.01 else 1.0
            rec[f"{f1}+{f2}"] = lift
        repo_lifts.append(rec)

    lift_df = pd.DataFrame(repo_lifts).set_index("repo")
    return pd.Series(global_lifts), lift_df


# ---------------------------------------------------------------------------
# 5. Correlation Structure Per Repo
# ---------------------------------------------------------------------------
def compute_correlation_structure(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each repo, compute Spearman rank correlations between all feature pairs.
    This captures feature interdependencies — different correlation structures
    indicate genuinely different development patterns.
    """
    print("[5] Computing per-repo correlation structure...")
    records = []
    for repo, g in df.groupby("repo"):
        rec = {"repo": repo}
        for f1, f2 in BINARY_PAIRS:
            vals1 = g[f1].values
            vals2 = g[f2].values
            # Spearman rank correlation (robust to outliers)
            if len(vals1) > 20:
                rho, _ = stats.spearmanr(vals1, vals2)
                rec[f"corr_{f1}+{f2}"] = rho if np.isfinite(rho) else 0.0
            else:
                rec[f"corr_{f1}+{f2}"] = 0.0
        records.append(rec)
    corr_df = pd.DataFrame(records).set_index("repo")
    print(f"    {len(corr_df)} repos × {corr_df.shape[1]} correlation features")
    return corr_df


# ---------------------------------------------------------------------------
# 5b. Correlation Fingerprints
# ---------------------------------------------------------------------------
def compute_correlation_fingerprints(corr_df: pd.DataFrame, sig_df: pd.DataFrame) -> pd.DataFrame:
    """
    Higher-level similarity: compare repos by their *correlation structure*.
    Flatten each repo's Spearman correlation matrix into a vector, then compute
    cosine similarity. Repos that are similar here have similar *internal
    feature interdependencies* regardless of scale.
    """
    print("[5b] Computing correlation fingerprints...")
    vals = corr_df.fillna(0).values
    X_norm = normalize(vals, norm="l2", axis=1)
    cos_sim = X_norm @ X_norm.T
    repos = corr_df.index.tolist()
    fp_df = pd.DataFrame(cos_sim, index=repos, columns=repos)

    triu = cos_sim[np.triu_indices_from(cos_sim, k=1)]
    print(f"    Correlation fingerprint similarity: mean={triu.mean():.3f}, "
          f"std={triu.std():.3f}, range=[{triu.min():.3f}, {triu.max():.3f}]")

    # Same-language vs cross-language
    same_lang, cross_lang = [], []
    for i in range(len(repos)):
        for j in range(i + 1, len(repos)):
            sim = cos_sim[i, j]
            r1, r2 = repos[i], repos[j]
            if r1 in sig_df.index and r2 in sig_df.index:
                l1 = sig_df.loc[r1, "language"]
                l2 = sig_df.loc[r2, "language"]
                if l1 == l2:
                    same_lang.append(sim)
                else:
                    cross_lang.append(sim)

    if same_lang and cross_lang:
        ks_stat, ks_p = stats.ks_2samp(same_lang, cross_lang)
        print(f"    Same-language mean={np.mean(same_lang):.3f}, "
              f"cross-language mean={np.mean(cross_lang):.3f}, KS p={ks_p:.4f}")

    # Most variable correlation pairs
    print("    Most variable correlation features across repos:")
    for col in corr_df.columns:
        r = corr_df[col].max() - corr_df[col].min()
        if r > 0.8:
            print(f"      {col}: range={r:.3f}")

    return fp_df


# ---------------------------------------------------------------------------
# 5c. Size-Stratified Co-occurrence Analysis
# ---------------------------------------------------------------------------
def compute_size_stratified_cooccurrence(df: pd.DataFrame) -> dict:
    """
    Confirm whether co-occurrence lifts are genuine or confounded with size.
    Stratify commits by size (1 file, 2-5 files, >5 files) and recompute lifts.
    """
    print("[5c] Computing size-stratified co-occurrence...")
    strata = {
        "1_file": df[df["files_changed"] == 1],
        "2-5_files": df[(df["files_changed"] >= 2) & (df["files_changed"] <= 5)],
        ">5_files": df[df["files_changed"] > 5],
    }

    key_pairs = [
        ("test_ratio", "cross_boundary"),
        ("total_churn", "file_churn_gini"),
        ("total_churn", "files_changed"),
        ("add_delete_ratio", "test_ratio"),
        ("max_file_churn", "file_churn_gini"),
    ]

    results = {}
    for stratum_name, sdf in strata.items():
        if len(sdf) < 100:
            continue
        lifts = {}
        for f1, f2 in key_pairs:
            med1 = sdf[f1].median()
            med2 = sdf[f2].median()
            hi1 = sdf[f1] > med1
            hi2 = sdf[f2] > med2
            p_both = (hi1 & hi2).mean()
            p1 = hi1.mean()
            p2 = hi2.mean()
            denom = p1 * p2
            lift = p_both / denom if denom > 0.01 else 1.0
            lifts[f"{f1}+{f2}"] = round(lift, 3)
        results[stratum_name] = {"n": len(sdf), "lifts": lifts}
        print(f"    {stratum_name} (n={len(sdf):,}):")
        for pair, l in lifts.items():
            flag = " <-- confounded!" if abs(l - 1.0) < 0.15 and stratum_name == ">5_files" else ""
            print(f"      {pair}: {l:.3f}x{flag}")

    return results


# ---------------------------------------------------------------------------
# 5d. Project Direction Compass
# ---------------------------------------------------------------------------
def compute_project_compass(df: pd.DataFrame, sig_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a 4D 'direction compass' for each repo from temporal trend analysis.

    Dimensions:
    - scatter: are commits touching more files over time? (single_file_rate trend)
    - integration: are tests being integrated more? (test_touching_rate trend)
    - maturation: is the project shifting from addition to modification? (pure_add_rate trend)
    - complexity: are commits becoming more bursty? (tail_heaviness trend)

    Each dimension is the Spearman rho of that metric vs time, signed.
    """
    print("[5d] Computing project direction compass...")
    records = []
    for repo, g in df.groupby("repo"):
        g_sorted = g.sort_values("timestamp")
        n = len(g_sorted)
        if n < 200:
            continue

        lang = g["language"].iloc[0]
        g_sorted["date"] = pd.to_datetime(g_sorted["timestamp"], unit="s")
        g_sorted["quarter"] = g_sorted["date"].dt.to_period("Q").astype(str)
        quarters = g_sorted.groupby("quarter")

        q_data = []
        for qname, qg in quarters:
            if len(qg) < 10:
                continue
            mf = qg[qg["files_changed"] > 1]
            rec = {
                "quarter": qname,
                "single_file_rate": (qg["files_changed"] == 1).mean(),
                "test_touching_rate": (qg["test_ratio"] > 0).mean(),
                "cross_boundary_rate": (qg["cross_boundary"] > 0).mean(),
                "pure_add_rate": (qg["add_delete_ratio"] == 1.0).mean(),
                "tail_heaviness": qg["total_churn"].quantile(0.95) / max(qg["total_churn"].median(), 1),
            }
            q_data.append(rec)

        if len(q_data) < 8:
            continue

        qdf = pd.DataFrame(q_data)
        x = np.arange(len(qdf))

        # Compute compass dimensions
        compass = {"repo": repo, "language": lang, "n_quarters": len(qdf), "n_commits": n}

        metric_to_dim = {
            "single_file_rate": "scatter",
            "test_touching_rate": "integration",
            "pure_add_rate": "maturation",
            "tail_heaviness": "complexity",
            "cross_boundary_rate": "cross_boundary",
        }

        for metric, dim in metric_to_dim.items():
            vals = qdf[metric].dropna().values
            if len(vals) >= 8:
                rho, p = stats.spearmanr(np.arange(len(vals)), vals)
                if np.isfinite(rho) and p < 0.05 and abs(rho) > 0.3:
                    # Flip scatter so positive = more scattered
                    if dim == "scatter":
                        compass[dim] = -rho
                    elif dim == "maturation":
                        compass[dim] = -rho  # flip: decreasing pure_add = maturing
                    else:
                        compass[dim] = rho
                else:
                    compass[dim] = 0.0
            else:
                compass[dim] = 0.0

        # Magnitude: how much is this repo changing overall?
        dims = ["scatter", "integration", "maturation", "complexity"]
        compass["direction_magnitude"] = np.sqrt(sum(compass.get(d, 0)**2 for d in dims))

        records.append(compass)

    compass_df = pd.DataFrame(records).set_index("repo")
    print(f"    {len(compass_df)} repos with direction compass computed")

    # Direction prediction: does scatter predict integration?
    sc = compass_df["scatter"].values
    ig = compass_df["integration"].values
    active_sc = sc[sc != 0]
    active_ig = ig[ig != 0]
    if len(active_sc) > 10 and len(active_ig) > 10:
        # repos that scatter also integrate?
        both_active = compass_df[(compass_df["scatter"] != 0) & (compass_df["integration"] != 0)]
        if len(both_active) > 5:
            rho, p = stats.spearmanr(both_active["scatter"], both_active["integration"])
            print(f"    Scatter↔Integration correlation: rho={rho:.3f}, p={p:.3f}")

    # Top movers
    top = compass_df.nlargest(5, "direction_magnitude")
    print("    Most changing repos:")
    for repo, row in top.iterrows():
        dims_str = ", ".join(f"{d}={row[d]:+.2f}" for d in ["scatter", "integration", "maturation", "complexity"] if row[d] != 0)
        print(f"      {repo}: |dir|={row['direction_magnitude']:.3f} ({dims_str})")

    # Stationary repos
    static = compass_df[compass_df["direction_magnitude"] == 0]
    if len(static) > 0:
        print(f"    Stationary repos ({len(static)}): {', '.join(static.index[:10])}")

    return compass_df


# ---------------------------------------------------------------------------
# 5e. Stability Predictors
# ---------------------------------------------------------------------------
def compute_stability_predictors(df: pd.DataFrame, compass_df: pd.DataFrame,
                                  sig_df: pd.DataFrame) -> dict:
    """
    What predicts whether a repo's structural patterns are stable or evolving?
    Test: initial properties, repo size, repo age.
    """
    print("[5e] Computing stability predictors...")

    results = {}

    # Initial structural profiles (first 1/8 of history)
    initial_profiles = {}
    for repo, g in df.groupby("repo"):
        g_sorted = g.sort_values("timestamp")
        first_q = g_sorted.head(max(len(g_sorted) // 8, 50))
        initial_profiles[repo] = {
            "single_file_rate": (first_q["files_changed"] == 1).mean(),
            "test_rate": (first_q["test_ratio"] > 0).mean(),
            "file_churn_gini": first_q["file_churn_gini"].median(),
        }
    init_df = pd.DataFrame(initial_profiles).T

    # Merge with compass
    merged = init_df.join(compass_df[["direction_magnitude"]])
    merged = merged.dropna(subset=["direction_magnitude"])

    print("    Initial property → Direction magnitude:")
    for feat in ["single_file_rate", "test_rate", "file_churn_gini"]:
        rho, p = stats.spearmanr(merged[feat], merged["direction_magnitude"])
        if np.isfinite(rho):
            sig = "*" if p < 0.05 else ""
            print(f"      {feat:20s}: rho={rho:+.3f}, p={p:.3f}{sig}")
            results[f"init_{feat}_vs_dir_mag"] = {"rho": float(rho), "p": float(p)}

    # Repo size vs stability
    repo_sizes = df.groupby("repo").size()
    merged_size = pd.DataFrame({
        "size": repo_sizes,
        "dir_mag": compass_df["direction_magnitude"]
    }).dropna()
    rho, p = stats.spearmanr(merged_size["size"], merged_size["dir_mag"])
    print(f"    Size vs Direction Magnitude: rho={rho:+.3f}, p={p:.3f}")
    results["size_vs_dir_mag"] = {"rho": float(rho), "p": float(p)}

    # Feature stability hierarchy
    print("    Feature stability hierarchy (CV across windows):")
    feat_stability = {}
    for feat in WAVE1_FEATURES:
        per_window_medians = df.groupby(["repo", "window"])[feat].median()
        cvs = []
        for repo in df["repo"].unique():
            try:
                vals = per_window_medians.xs(repo, level="repo")
            except KeyError:
                continue
            if len(vals) > 3 and vals.mean() > 0:
                cvs.append(vals.std() / vals.mean())
        if cvs:
            med_cv = float(np.median(cvs))
            feat_stability[feat] = med_cv
            print(f"      {feat:20s}: median CV = {med_cv:.3f}")

    results["feature_stability"] = feat_stability

    # Language-specific evolution rates
    print("    Language-specific evolution rates:")
    lang_rates = {}
    for lang in compass_df["language"].unique():
        lc = compass_df[compass_df["language"] == lang]
        if len(lc) >= 3:
            active = (lc["direction_magnitude"] > 0).sum()
            mean_mag = float(lc["direction_magnitude"].mean())
            lang_rates[lang] = {"n_repos": len(lc), "active": int(active), "mean_mag": mean_mag}
            print(f"      {lang:12s}: {active}/{len(lc)} active, mean|dir|={mean_mag:.3f}")

    results["language_evolution_rates"] = lang_rates

    return results


# ---------------------------------------------------------------------------
# 5f. Co-occurrence Universality
# ---------------------------------------------------------------------------
def compute_cooccurrence_universality(df: pd.DataFrame) -> dict:
    """
    Which co-occurrence relationships are universal (hold across >80% of repos)?
    Universal = fundamental code change mechanics.
    Project-specific = culture/tooling differences.
    """
    print("[5f] Computing co-occurrence universality...")
    pair_data = {}
    n_repos = df["repo"].nunique()

    for f1, f2 in BINARY_PAIRS:
        key = f"{f1}+{f2}"
        pos, neg, neutral = 0, 0, 0
        lifts = []
        for repo, g in df.groupby("repo"):
            med1, med2 = g[f1].median(), g[f2].median()
            hi1, hi2 = g[f1] > med1, g[f2] > med2
            p_both = (hi1 & hi2).mean()
            denom = hi1.mean() * hi2.mean()
            lift = p_both / denom if denom > 0.01 else 1.0
            lifts.append(lift)
            if lift > 1.2:
                pos += 1
            elif lift < 0.8:
                neg += 1
            else:
                neutral += 1

        max_dir = max(pos, neg)
        pair_data[key] = {
            "pos": pos, "neg": neg, "neutral": neutral,
            "universality_pct": max_dir / n_repos * 100,
            "median_lift": float(np.median(lifts)),
            "direction": "positive" if pos > neg else "negative",
            "is_universal": max_dir / n_repos >= 0.8,
        }

    n_universal = sum(1 for v in pair_data.values() if v["is_universal"])
    print(f"    {n_universal}/{len(pair_data)} pairs are universal (>80% agreement)")

    # Top universal
    for key, data in sorted(pair_data.items(), key=lambda x: x[1]["universality_pct"], reverse=True)[:5]:
        print(f"      {key}: {data['direction']} in {max(data['pos'], data['neg'])}/{n_repos} "
              f"repos, lift={data['median_lift']:.3f}")

    # Project-specific (no consensus)
    specific = [(k, v) for k, v in pair_data.items() if v["universality_pct"] < 60]
    if specific:
        print(f"    {len(specific)} project-specific pairs (no consensus):")
        for key, data in specific:
            print(f"      {key}: pos={data['pos']}, neg={data['neg']}, neutral={data['neutral']}")

    return pair_data


# ---------------------------------------------------------------------------
# 5g. Structural Anomaly Scoring
# ---------------------------------------------------------------------------
def compute_anomaly_scores(df: pd.DataFrame) -> dict:
    """
    For each repo, score each commit's deviation from the repo's structural center.
    Flag outlier commits (>3 std devs from mean distance).
    """
    print("[5g] Computing structural anomaly scores...")

    anomaly_stats = {}
    for repo, g in df.groupby("repo"):
        X = g[WAVE1_FEATURES].fillna(0).values.astype(float)
        if len(X) < 50:
            continue

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        distances = np.sqrt(np.sum(X_scaled ** 2, axis=1))
        mean_d, std_d = distances.mean(), distances.std()
        threshold = mean_d + 3 * std_d
        n_anom = int((distances > threshold).sum())

        anomaly_stats[repo] = {
            "n_commits": len(g),
            "n_anomalous": n_anom,
            "pct_anomalous": round(n_anom / len(g) * 100, 2),
        }

    mean_anom = np.mean([d["pct_anomalous"] for d in anomaly_stats.values()])
    print(f"    Mean anomaly rate: {mean_anom:.1f}% across {len(anomaly_stats)} repos")

    sorted_a = sorted(anomaly_stats.items(), key=lambda x: x[1]["pct_anomalous"], reverse=True)
    print(f"    Highest: {sorted_a[0][0]} ({sorted_a[0][1]['pct_anomalous']:.1f}%)")
    print(f"    Lowest: {sorted_a[-1][0]} ({sorted_a[-1][1]['pct_anomalous']:.1f}%)")

    return anomaly_stats


# ---------------------------------------------------------------------------
# 5h. Review Risk Signals
# ---------------------------------------------------------------------------
def compute_review_risk_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Practical, actionable quality signals based on structural patterns.
    Not circular quality labels, but specific patterns that empirically
    indicate review-worthy commits.
    """
    print("[5h] Computing review risk signals...")

    records = []
    for repo, g in df.groupby("repo"):
        total = len(g)
        if total < 50:
            continue

        # High concentration without tests
        high_gini_no_test = ((g["file_churn_gini"] > g["file_churn_gini"].quantile(0.9)) &
                             (g["test_ratio"] == 0)).sum()
        # Large single-file changes (high max_file_churn in single-file commits)
        high_churn_single = ((g["max_file_churn"] > g["max_file_churn"].quantile(0.9)) &
                             (g["files_changed"] == 1)).sum()
        # Multi-file changes without any test coverage
        multi_no_test = ((g["cross_boundary"] == 0) & (g["files_changed"] > 3)).sum()
        # Large commits with no test activity
        large_no_test = ((g["total_churn"] > g["total_churn"].quantile(0.9)) &
                         (g["test_ratio"] == 0)).sum()

        records.append({
            "repo": repo,
            "concentrated_untested": round(high_gini_no_test / total * 100, 1),
            "large_single_file": round(high_churn_single / total * 100, 1),
            "scattered_untested": round(multi_no_test / total * 100, 1),
            "large_untested": round(large_no_test / total * 100, 1),
        })

    risk_df = pd.DataFrame(records).set_index("repo")
    risk_df["total_risk_pct"] = risk_df.sum(axis=1)

    print("    Review risk signals (median across repos):")
    for col in risk_df.columns:
        if col != "total_risk_pct":
            print(f"      {col:30s}: {risk_df[col].median():.1f}%")

    top = risk_df.nlargest(3, "total_risk_pct")
    print(f"    Highest total risk: {', '.join(f'{r}({v:.0f}%)' for r, v in zip(top.index, top['total_risk_pct']))}")

    return risk_df


# ---------------------------------------------------------------------------
# 5i. Direction-Based Repo Grouping
# ---------------------------------------------------------------------------
def compute_direction_clusters(compass_df: pd.DataFrame) -> tuple:
    """
    Cluster repos by their direction compass vectors.
    This groups repos by HOW they evolve, not WHAT they look like.
    """
    print("[5i] Computing direction-based repo clusters...")
    dims = ["scatter", "integration", "maturation", "complexity"]
    active = compass_df[compass_df["direction_magnitude"] > 0].copy()

    if len(active) < 10:
        print("    Not enough active repos for direction clustering")
        return active, {}

    X = active[dims].values
    X_norm = normalize(X, norm="l2", axis=1)

    best_k, best_sil, best_labels = 2, -1, None
    for k in range(2, 6):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_norm)
        if len(set(labels)) >= 2:
            sil = silhouette_score(X_norm, labels)
            if sil > best_sil:
                best_k, best_sil, best_labels = k, sil, labels

    active["dir_cluster"] = best_labels
    print(f"    Best k={best_k} (silhouette={best_sil:.3f})")

    cluster_profiles = {}
    for c in range(best_k):
        repos_c = active[active["dir_cluster"] == c].index.tolist()
        mean_dir = active.loc[repos_c, dims].mean()
        dominant = max(dims, key=lambda d: abs(mean_dir[d]))
        cluster_profiles[c] = {
            "repos": repos_c,
            "dominant": dominant,
            "mean_direction": {d: float(mean_dir[d]) for d in dims},
        }
        print(f"    Cluster {c} ({len(repos_c)} repos): dominant={dominant}({mean_dir[dominant]:+.2f})")
        print(f"      Repos: {', '.join(repos_c[:6])}" + (f" + {len(repos_c)-6} more" if len(repos_c) > 6 else ""))

    return active, cluster_profiles


# ---------------------------------------------------------------------------
# 5j. Cross-Temporal Co-occurrence Stability
# ---------------------------------------------------------------------------
def compute_cross_temporal_stability(df: pd.DataFrame) -> dict:
    """
    Test whether universal co-occurrence relationships are stable across eras.
    Split data at 2023-01-01, compute per-repo lifts in each era,
    then check if the same pairs remain universal.
    """
    print("[5j] Computing cross-temporal co-occurrence stability...")
    boundary = pd.Timestamp("2023-01-01").timestamp()
    pre = df[df["timestamp"] < boundary]
    post = df[df["timestamp"] >= boundary]

    if len(pre) < 1000 or len(post) < 1000:
        print("    Insufficient data for cross-temporal analysis")
        return {}

    results = {}
    for era_label, era_df in [("pre_2023", pre), ("post_2023", post)]:
        era_repos = era_df["repo"].unique()
        pair_agreement = {}
        for f1, f2 in BINARY_PAIRS:
            pos, neg, neutral = 0, 0, 0
            for repo in era_repos:
                g = era_df[era_df["repo"] == repo]
                if len(g) < 30:
                    continue
                med1 = g[f1].median()
                med2 = g[f2].median()
                hi1 = g[f1] > med1
                hi2 = g[f2] > med2
                p_both = (hi1 & hi2).mean()
                p1, p2 = hi1.mean(), hi2.mean()
                denom = p1 * p2
                lift = p_both / denom if denom > 0.01 else 1.0
                if lift > 1.2:
                    pos += 1
                elif lift < 0.8:
                    neg += 1
                else:
                    neutral += 1
            total = pos + neg + neutral
            if total > 0:
                pct = max(pos, neg) / total * 100
                pair_agreement[f"{f1}+{f2}"] = {
                    "pos": pos, "neg": neg, "neutral": neutral,
                    "universality_pct": round(pct, 1),
                    "is_universal": pct >= 80,
                }
        n_universal = sum(1 for v in pair_agreement.values() if v["is_universal"])
        results[era_label] = {
            "n_repos": len(era_repos),
            "n_universal": n_universal,
            "n_total": len(pair_agreement),
            "pairs": pair_agreement,
        }
        print(f"    {era_label}: {n_universal}/{len(pair_agreement)} universal pairs "
              f"across {len(era_repos)} repos")

    # Compare stability
    if "pre_2023" in results and "post_2023" in results:
        pre_univ = {k for k, v in results["pre_2023"]["pairs"].items() if v["is_universal"]}
        post_univ = {k for k, v in results["post_2023"]["pairs"].items() if v["is_universal"]}
        stable = pre_univ & post_univ
        gained = post_univ - pre_univ
        lost = pre_univ - post_univ
        results["stability"] = {
            "stable_universals": len(stable),
            "gained": list(gained),
            "lost": list(lost),
        }
        print(f"    Stable universals: {len(stable)}, gained: {len(gained)}, lost: {len(lost)}")

    return results


# ---------------------------------------------------------------------------
# 5k. Multi-Layer Similarity Network
# ---------------------------------------------------------------------------
def compute_similarity_network(sig_df: pd.DataFrame, fp_df: pd.DataFrame,
                                compass_df: pd.DataFrame) -> dict:
    """
    Combine distributional similarity (40%), correlation fingerprint similarity (30%),
    and direction compass similarity (30%) into a unified network.
    Report nearest neighbors per repo.
    """
    print("[5k] Computing multi-layer similarity network...")

    repos = sig_df.index.tolist()
    n = len(repos)

    # Layer 1: distributional signature similarity (already have cos_df)
    num_cols = [c for c in sig_df.select_dtypes(include=[np.number]).columns if c != "n_commits"]
    X_sig = sig_df[num_cols].fillna(0).values
    X_sig_norm = normalize(X_sig, norm="l2", axis=1)
    dist_sim = X_sig_norm @ X_sig_norm.T

    # Layer 2: correlation fingerprint similarity
    fp_repos = [r for r in repos if r in fp_df.index and r in fp_df.columns]
    fp_sim = np.eye(n)
    for i, ri in enumerate(repos):
        for j, rj in enumerate(repos):
            if ri in fp_df.index and rj in fp_df.columns:
                fp_sim[i, j] = fp_df.loc[ri, rj]

    # Layer 3: direction compass similarity (cosine on direction vectors)
    dims = ["scatter", "integration", "maturation", "complexity"]
    dir_sim = np.eye(n)
    compass_repos = set(compass_df.index) if compass_df is not None else set()
    for i, ri in enumerate(repos):
        for j, rj in enumerate(repos):
            if i == j:
                continue
            if ri in compass_repos and rj in compass_repos:
                v1 = compass_df.loc[ri, dims].values.astype(float)
                v2 = compass_df.loc[rj, dims].values.astype(float)
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 > 0 and n2 > 0:
                    dir_sim[i, j] = np.dot(v1, v2) / (n1 * n2)
                    # Remap from [-1,1] to [0,1]
                    dir_sim[i, j] = (dir_sim[i, j] + 1) / 2

    # Combined: 40% distributional + 30% fingerprint + 30% direction
    combined_sim = 0.4 * dist_sim + 0.3 * fp_sim + 0.3 * dir_sim

    # Nearest neighbors
    network = {}
    for i, repo in enumerate(repos):
        sims = combined_sim[i].copy()
        sims[i] = -1  # exclude self
        top3_idx = np.argsort(sims)[::-1][:3]
        network[repo] = [
            {"repo": repos[j], "sim": round(float(sims[j]), 4)}
            for j in top3_idx
        ]

    print("    Sample nearest neighbors:")
    for repo in list(network.keys())[:5]:
        neighbors = ", ".join(f"{n['repo']}({n['sim']:.3f})" for n in network[repo])
        print(f"      {repo}: {neighbors}")

    return network


# ---------------------------------------------------------------------------
# 5l. Temporal Synchronization
# ---------------------------------------------------------------------------
def compute_temporal_synchronization(df: pd.DataFrame) -> dict:
    """
    Test whether repos evolve together or independently.
    For each pair of repos, compute the Spearman correlation of their
    per-window median total_churn over time. If repos synchronize,
    we'd see high positive correlations.
    """
    print("[5l] Computing temporal synchronization across repos...")

    # Compute per-repo per-window median total_churn
    repos = df["repo"].unique()
    pivot = df.groupby(["repo", "window"])["total_churn"].median().unstack(level="window")

    # Only keep repos with enough windows
    pivot = pivot.dropna(thresh=4)  # at least 4 non-null windows
    repos_used = pivot.index.tolist()

    if len(repos_used) < 5:
        print("    Not enough repos with overlapping windows")
        return {}

    # For each pair, compute Spearman correlation on overlapping windows
    correlations = []
    n_pairs = 0
    for i in range(len(repos_used)):
        for j in range(i + 1, len(repos_used)):
            r1, r2 = repos_used[i], repos_used[j]
            s1 = pivot.loc[r1].dropna()
            s2 = pivot.loc[r2].dropna()
            common = s1.index.intersection(s2.index)
            if len(common) >= 4:
                rho, p = stats.spearmanr(s1[common], s2[common])
                if np.isfinite(rho):
                    correlations.append(rho)
                    n_pairs += 1

    if not correlations:
        print("    No valid pairs found")
        return {}

    corrs = np.array(correlations)
    n_positive = int((corrs > 0.3).sum())
    n_negative = int((corrs < -0.3).sum())
    n_neutral = int(n_pairs - n_positive - n_negative)

    results = {
        "n_pairs": n_pairs,
        "mean_rho": round(float(corrs.mean()), 4),
        "std_rho": round(float(corrs.std()), 4),
        "n_positive_significant": n_positive,
        "n_negative_significant": n_negative,
        "n_neutral": n_neutral,
        "pct_positive": round(n_positive / n_pairs * 100, 1),
        "pct_negative": round(n_negative / n_pairs * 100, 1),
    }

    print(f"    {n_pairs} repo pairs analyzed")
    print(f"    Mean cross-repo rho: {results['mean_rho']:.4f} (std={results['std_rho']:.3f})")
    print(f"    Positive (rho>0.3): {n_positive} ({results['pct_positive']:.1f}%)")
    print(f"    Negative (rho<-0.3): {n_negative} ({results['pct_negative']:.1f}%)")
    print(f"    Neutral: {n_neutral}")

    return results


# ---------------------------------------------------------------------------
# 5m. Direction × Risk Interplay
# ---------------------------------------------------------------------------
def compute_direction_risk_interplay(active_dir_df: pd.DataFrame,
                                      dir_cluster_profiles: dict,
                                      risk_df: pd.DataFrame) -> dict:
    """
    Analyze whether evolution archetypes predict review risk levels.
    """
    print("[5m] Computing direction × risk interplay...")

    if "dir_cluster" not in active_dir_df.columns or len(dir_cluster_profiles) == 0:
        print("    No direction clusters available")
        return {}

    results = {}
    for c, profile in dir_cluster_profiles.items():
        repos_c = [r for r in profile["repos"] if r in risk_df.index]
        if not repos_c:
            continue
        mean_risk = float(risk_df.loc[repos_c, "total_risk_pct"].mean())
        results[c] = {
            "dominant": profile["dominant"],
            "n_repos": len(repos_c),
            "mean_total_risk_pct": round(mean_risk, 1),
            "repos": repos_c,
        }
        print(f"    Cluster {c} ({profile['dominant']}): "
              f"mean risk = {mean_risk:.1f}% across {len(repos_c)} repos")

    # Correlation between direction magnitude and total risk
    common = active_dir_df.index.intersection(risk_df.index)
    if len(common) >= 5:
        rho, p = stats.spearmanr(
            active_dir_df.loc[common, "direction_magnitude"],
            risk_df.loc[common, "total_risk_pct"],
        )
        results["magnitude_risk_correlation"] = {
            "rho": round(float(rho), 3) if np.isfinite(rho) else 0,
            "p": round(float(p), 4) if np.isfinite(p) else 1,
        }
        print(f"    Direction magnitude vs risk: rho={rho:.3f}, p={p:.4f}")

    return results


# ---------------------------------------------------------------------------
# 5n. Universal Power Law of Commit Sizes
# ---------------------------------------------------------------------------
def compute_power_law_analysis(df: pd.DataFrame) -> dict:
    """
    Test whether commit size distributions follow a universal power law.
    Fit Pareto tail exponent (alpha) to each repo's total_churn distribution.
    """
    print("[5n] Computing power law analysis of commit sizes...")

    results = {}
    for repo, g in df.groupby("repo"):
        vals = g["total_churn"].dropna()
        vals = vals[vals > 0]
        if len(vals) < 100:
            continue

        lang = g["language"].iloc[0]
        threshold = np.quantile(vals, 0.9)
        tail = vals[vals >= threshold]
        alpha = np.nan
        if len(tail) > 10:
            alpha = 1 + len(tail) / np.sum(np.log(tail / threshold))

        results[repo] = {
            "tail_alpha": float(alpha) if np.isfinite(alpha) else None,
            "skewness": float(vals.skew()),
            "kurtosis": float(vals.kurtosis()),
            "log_skew": float(np.log(vals).skew()),
            "p90_p50_ratio": float(vals.quantile(0.90) / max(vals.quantile(0.50), 1)),
            "language": lang,
        }

    alphas = [v["tail_alpha"] for v in results.values() if v["tail_alpha"] is not None]
    print(f"    Global tail exponent: alpha = {np.mean(alphas):.3f} +/- {np.std(alphas):.3f}")
    print(f"    CV = {np.std(alphas)/np.mean(alphas):.1%} (very low = universal)")
    print(f"    Range: [{np.min(alphas):.2f}, {np.max(alphas):.2f}]")

    # By language
    lang_alphas = {}
    for repo, data in results.items():
        if data["tail_alpha"] is not None:
            lang_alphas.setdefault(data["language"], []).append(data["tail_alpha"])

    print("    By language:")
    for lang, vals in sorted(lang_alphas.items(), key=lambda x: np.mean(x[1])):
        print(f"      {lang:12s}: {np.mean(vals):.2f} +/- {np.std(vals):.2f}")

    # Eta^2 by language
    all_a = [a for vals in lang_alphas.values() for a in vals]
    ss_between = sum(len(v) * (np.mean(v) - np.mean(all_a))**2 for v in lang_alphas.values())
    ss_total = sum((a - np.mean(all_a))**2 for a in all_a)
    eta2 = ss_between / ss_total if ss_total > 0 else 0
    print(f"    Language explains {eta2:.1%} of alpha variance")

    summary = {
        "global_alpha_mean": round(float(np.mean(alphas)), 3),
        "global_alpha_std": round(float(np.std(alphas)), 3),
        "global_alpha_cv": round(float(np.std(alphas) / np.mean(alphas)), 3),
        "language_eta2": round(float(eta2), 3),
        "per_repo": {repo: data["tail_alpha"] for repo, data in results.items()
                     if data["tail_alpha"] is not None},
    }

    return summary


# ---------------------------------------------------------------------------
# 5o. Language-Specific Co-occurrence Deviation
# ---------------------------------------------------------------------------
def compute_language_cooccurrence_deviation(df: pd.DataFrame) -> dict:
    """
    Test whether same-language repos share unique co-occurrence patterns.
    Compute per-language lift deviation from the global lift for each pair.
    """
    print("[5o] Computing language-specific co-occurrence deviations...")

    # Global lift per pair
    global_lifts = {}
    for f1, f2 in BINARY_PAIRS:
        key = f"{f1}+{f2}"
        med1, med2 = df[f1].median(), df[f2].median()
        hi1, hi2 = df[f1] > med1, df[f2] > med2
        p_both = (hi1 & hi2).mean()
        p1, p2 = hi1.mean(), hi2.mean()
        global_lifts[key] = p_both / (p1 * p2) if p1 * p2 > 0.01 else 1.0

    # Per-language deviation
    lang_deviations = {}
    for lang, lg in df.groupby("language"):
        deviations = {}
        for f1, f2 in BINARY_PAIRS:
            key = f"{f1}+{f2}"
            med1, med2 = lg[f1].median(), lg[f2].median()
            hi1, hi2 = lg[f1] > med1, lg[f2] > med2
            p_both = (hi1 & hi2).mean()
            p1, p2 = hi1.mean(), hi2.mean()
            lang_lift = p_both / (p1 * p2) if p1 * p2 > 0.01 else 1.0
            deviations[key] = round(lang_lift - global_lifts[key], 3)
        lang_deviations[lang] = deviations

    # Find most language-specific pairs
    pair_ranges = {}
    for key in global_lifts:
        devs = [lang_deviations[lang][key] for lang in lang_deviations]
        pair_ranges[key] = max(devs) - min(devs)

    top_specific = sorted(pair_ranges.items(), key=lambda x: x[1], reverse=True)[:5]
    print("    Most language-specific co-occurrence pairs:")
    for key, rang in top_specific:
        extremes = [(lang, lang_deviations[lang][key]) for lang in lang_deviations]
        extremes.sort(key=lambda x: x[1])
        print(f"      {key:40s}: range={rang:.2f} "
              f"(low={extremes[0][0]}:{extremes[0][1]:+.2f}, "
              f"high={extremes[-1][0]}:{extremes[-1][1]:+.2f})")

    return {
        "pair_ranges": {k: round(v, 3) for k, v in pair_ranges.items()},
        "lang_deviations": lang_deviations,
        "most_language_specific": [k for k, _ in top_specific],
    }


# ---------------------------------------------------------------------------
# 5p. Structural Maturity Index
# ---------------------------------------------------------------------------
def compute_structural_maturity(df: pd.DataFrame, compass_df: pd.DataFrame) -> pd.DataFrame:
    """
    Measure where each repo sits along the universal evolution trajectory.
    Not a circular quality score — based on observed universal trends.
    """
    print("[5p] Computing structural maturity index...")

    records = []
    for repo, g in df.groupby("repo"):
        if len(g) < 100:
            continue
        lang = g["language"].iloc[0]

        # Components based on universal trend endpoints
        scatter = 1 - (g["files_changed"] == 1).mean()  # more scattered = further along
        integration = (g["test_ratio"] > 0).mean()  # more test-integrated
        maturation = 1 - (g["add_delete_ratio"] == 1.0).mean()  # less purely additive
        balance = 1 - abs(g["add_delete_ratio"].mean() - 0.5) * 2  # balanced refactoring

        composite = (scatter + integration + maturation + balance) / 4

        records.append({
            "repo": repo,
            "language": lang,
            "scatter_position": round(scatter, 3),
            "integration_position": round(integration, 3),
            "maturation_position": round(maturation, 3),
            "balance_position": round(balance, 3),
            "maturity_index": round(composite, 3),
        })

    mat_df = pd.DataFrame(records).set_index("repo")
    mat_df = mat_df.sort_values("maturity_index", ascending=False)

    print("    Most mature (furthest along universal trajectory):")
    for repo, row in mat_df.head(5).iterrows():
        print(f"      {repo:25s}: {row['maturity_index']:.3f} "
              f"(scatter={row['scatter_position']:.2f}, integ={row['integration_position']:.2f})")

    print("    Least mature:")
    for repo, row in mat_df.tail(3).iterrows():
        print(f"      {repo:25s}: {row['maturity_index']:.3f}")

    # By language
    print("    By language:")
    for lang, lg in mat_df.groupby("language"):
        print(f"      {lang:12s}: mean={lg['maturity_index'].mean():.3f} (std={lg['maturity_index'].std():.3f})")

    # Correlation with direction magnitude
    if compass_df is not None:
        common = mat_df.index.intersection(compass_df.index)
        if len(common) >= 5:
            rho, p = stats.spearmanr(
                mat_df.loc[common, "maturity_index"],
                compass_df.loc[common, "direction_magnitude"],
            )
            print(f"    Maturity vs direction magnitude: rho={rho:.3f}, p={p:.4f}")

    return mat_df


# ---------------------------------------------------------------------------
# 6. Temporal Evolution — Signature Drift
# ---------------------------------------------------------------------------
def compute_temporal_drift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Split each repo's history into halves. Recompute distributional signatures
    for each half. Measure the drift between halves using cosine distance.

    Also compute per-feature directional shifts.
    """
    print("[6] Computing temporal drift...")
    records = []
    for repo, g in df.groupby("repo"):
        g_sorted = g.sort_values("timestamp")
        n = len(g_sorted)
        if n < 100:
            continue
        half = n // 2
        first = g_sorted.iloc[:half]
        second = g_sorted.iloc[half:]

        rec = {"repo": repo, "language": g["language"].iloc[0], "n_commits": n}

        # Compute signatures for each half
        sig_first = []
        sig_second = []
        for feat in WAVE1_FEATURES:
            v1 = first[feat].dropna()
            v2 = second[feat].dropna()
            if len(v1) < 10 or len(v2) < 10:
                sig_first.extend([0]*5)
                sig_second.extend([0]*5)
                continue
            for q in [0.10, 0.25, 0.50, 0.75, 0.90]:
                sig_first.append(v1.quantile(q))
                sig_second.append(v2.quantile(q))

            # Directional shift per feature (median shift as percentile of first half)
            med2 = v2.median()
            pct_shift = stats.percentileofscore(v1, med2) - 50.0
            rec[f"{feat}_shift"] = pct_shift

            # KS test between halves
            ks_stat, ks_p = stats.ks_2samp(v1, v2)
            rec[f"{feat}_ks"] = ks_stat
            rec[f"{feat}_ks_p"] = ks_p

        # Cosine distance between signature vectors
        s1 = np.array(sig_first)
        s2 = np.array(sig_second)
        norm1 = np.linalg.norm(s1)
        norm2 = np.linalg.norm(s2)
        if norm1 > 0 and norm2 > 0:
            cos_sim = np.dot(s1, s2) / (norm1 * norm2)
            rec["temporal_cosine_dist"] = 1 - cos_sim
        else:
            rec["temporal_cosine_dist"] = 0.0

        # Co-occurrence drift: recompute lifts for each half
        for f1, f2 in [("total_churn", "test_ratio"),
                        ("files_changed", "cross_boundary"),
                        ("max_file_churn", "file_churn_gini"),
                        ("total_churn", "files_changed")]:
            for label, half_df in [("first", first), ("second", second)]:
                med1 = half_df[f1].median()
                med2_val = half_df[f2].median()
                hi1 = half_df[f1] > med1
                hi2 = half_df[f2] > med2_val
                p_both = (hi1 & hi2).mean()
                p1 = hi1.mean()
                p2 = hi2.mean()
                denom = p1 * p2
                lift = p_both / denom if denom > 0.01 else 1.0
                rec[f"lift_{f1}+{f2}_{label}"] = lift

        # Lift change between halves
        for f1, f2 in [("total_churn", "test_ratio"),
                        ("files_changed", "cross_boundary"),
                        ("max_file_churn", "file_churn_gini"),
                        ("total_churn", "files_changed")]:
            lift_1 = rec.get(f"lift_{f1}+{f2}_first", 1.0)
            lift_2 = rec.get(f"lift_{f1}+{f2}_second", 1.0)
            rec[f"lift_delta_{f1}+{f2}"] = lift_2 - lift_1

        records.append(rec)

    drift_df = pd.DataFrame(records).set_index("repo")
    print(f"    {len(drift_df)} repos with temporal drift computed")

    # Most drifting repos
    if "temporal_cosine_dist" in drift_df.columns:
        top_drift = drift_df["temporal_cosine_dist"].nlargest(10)
        print("    Most drifting repos (cosine distance first→second half):")
        for repo, d in top_drift.items():
            print(f"      {repo:25s} {d:.4f}")

    return drift_df


# ---------------------------------------------------------------------------
# 7. Natural Clustering (No Quality Labels)
# ---------------------------------------------------------------------------
def find_natural_clusters(sig_df: pd.DataFrame, corr_df: pd.DataFrame,
                          lift_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Combine distributional signatures, correlation structure, and co-occurrence
    lifts into a unified feature space. Find natural clusters.
    """
    print("[7] Finding natural clusters...")

    # Merge all features
    num_cols_sig = [c for c in sig_df.select_dtypes(include=[np.number]).columns
                    if c != "n_commits"]
    num_cols_lift = [c for c in lift_df.select_dtypes(include=[np.number]).columns]
    num_cols_corr = list(corr_df.columns)

    combined = pd.DataFrame(index=sig_df.index)
    combined = combined.join(sig_df[num_cols_sig])
    combined = combined.join(lift_df[num_cols_lift], rsuffix="_lift")
    combined = combined.join(corr_df, rsuffix="_corr")
    combined = combined.fillna(0)

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(combined.values)

    # Try k from 2 to 8
    results = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        results[k] = {"silhouette": sil, "labels": labels}
        print(f"    k={k}: silhouette={sil:.3f}")

    best_k = max(results, key=lambda k: results[k]["silhouette"])
    best_labels = results[best_k]["labels"]
    print(f"    Best k={best_k} (silhouette={results[best_k]['silhouette']:.3f})")

    # PCA for visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    cluster_df = pd.DataFrame({
        "repo": combined.index,
        "cluster": best_labels,
        "pca1": X_pca[:, 0],
        "pca2": X_pca[:, 1],
        "language": sig_df.loc[combined.index, "language"].values,
    }).set_index("repo")

    # Describe each cluster
    for c in range(best_k):
        repos_in = cluster_df[cluster_df["cluster"] == c].index.tolist()
        langs = cluster_df.loc[repos_in, "language"].value_counts()
        n_commits = sig_df.loc[repos_in, "n_commits"].values
        print(f"\n    Cluster {c} ({len(repos_in)} repos):")
        print(f"      Repos: {', '.join(repos_in[:10])}" +
              (f" + {len(repos_in)-10} more" if len(repos_in) > 10 else ""))
        print(f"      Languages: {dict(langs)}")
        print(f"      Median commits: {np.median(n_commits):.0f}")

    return cluster_df, results


# ---------------------------------------------------------------------------
# 8. Distinguishing Features Per Cluster
# ---------------------------------------------------------------------------
def compute_cluster_profiles(df: pd.DataFrame, cluster_df: pd.DataFrame,
                             sig_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each cluster, compute the median of each feature across repos in that cluster.
    Then compute which features most distinguish each cluster from the rest.
    """
    print("\n[8] Computing cluster distinguishing features...")
    profiles = []
    for c in sorted(cluster_df["cluster"].unique()):
        repos_in = cluster_df[cluster_df["cluster"] == c].index.tolist()
        repos_out = cluster_df[cluster_df["cluster"] != c].index.tolist()

        rec = {"cluster": c, "n_repos": len(repos_in)}

        # For each Wave1 feature, compare the cluster's repos vs all others
        for feat in WAVE1_FEATURES:
            in_vals = df[df["repo"].isin(repos_in)][feat]
            out_vals = df[df["repo"].isin(repos_out)][feat]

            rec[f"{feat}_median_in"] = in_vals.median()
            rec[f"{feat}_median_out"] = out_vals.median()

            # Effect size: (median_in - median_out) / pooled_std
            pooled_std = pd.concat([in_vals, out_vals]).std()
            if pooled_std > 0:
                rec[f"{feat}_effect"] = (in_vals.median() - out_vals.median()) / pooled_std
            else:
                rec[f"{feat}_effect"] = 0

            # KS test
            ks_stat, ks_p = stats.ks_2samp(
                in_vals.sample(min(5000, len(in_vals)), random_state=42),
                out_vals.sample(min(5000, len(out_vals)), random_state=42)
            )
            rec[f"{feat}_ks"] = ks_stat
            rec[f"{feat}_ks_p"] = ks_p

        profiles.append(rec)

    profile_df = pd.DataFrame(profiles)

    # Print distinguishing features
    for _, row in profile_df.iterrows():
        c = int(row["cluster"])
        effects = {feat: row[f"{feat}_effect"] for feat in WAVE1_FEATURES}
        sorted_effects = sorted(effects.items(), key=lambda x: abs(x[1]), reverse=True)
        print(f"\n    Cluster {c} — top distinguishing features:")
        for feat, eff in sorted_effects[:4]:
            direction = "higher" if eff > 0 else "lower"
            print(f"      {feat}: {eff:+.3f} ({direction})")

    return profile_df


# ---------------------------------------------------------------------------
# 9. Figures
# ---------------------------------------------------------------------------
def plot_cosine_heatmap(cos_df: pd.DataFrame, cluster_df: pd.DataFrame):
    """Fig E1: Cosine similarity heatmap between repo distributional signatures."""
    print("\n[Fig] Cosine similarity heatmap...")

    # Sort repos by cluster
    order = cluster_df.sort_values("cluster").index.tolist()
    order = [r for r in order if r in cos_df.index]
    cos_sorted = cos_df.loc[order, order]

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cos_sorted.values, cmap="RdYlBu_r", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(order)))
    ax.set_yticks(range(len(order)))
    ax.set_xticklabels(order, rotation=90, fontsize=6)
    ax.set_yticklabels(order, fontsize=6)

    # Cluster boundaries
    boundaries = []
    prev_c = cluster_df.loc[order[0], "cluster"]
    for i, r in enumerate(order):
        c = cluster_df.loc[r, "cluster"]
        if c != prev_c:
            boundaries.append(i - 0.5)
            prev_c = c
    for b in boundaries:
        ax.axhline(b, color="black", linewidth=1.5)
        ax.axvline(b, color="black", linewidth=1.5)

    plt.colorbar(im, label="Cosine Similarity", shrink=0.8)
    ax.set_title("Repo Similarity (Distributional Signatures)", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_cosine.pdf", dpi=150)
    plt.close(fig)


def plot_cluster_scatter(cluster_df: pd.DataFrame, sig_df: pd.DataFrame):
    """Fig E2: PCA scatter colored by natural cluster."""
    print("[Fig] Cluster scatter...")

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.Set2(np.linspace(0, 1, cluster_df["cluster"].nunique()))

    for c in sorted(cluster_df["cluster"].unique()):
        mask = cluster_df["cluster"] == c
        ax.scatter(
            cluster_df.loc[mask, "pca1"],
            cluster_df.loc[mask, "pca2"],
            c=[colors[c]], label=f"Cluster {c}",
            s=80, alpha=0.8, edgecolors="black", linewidth=0.5,
        )
        # Label repos
        for repo in cluster_df[mask].index:
            ax.annotate(
                repo, (cluster_df.loc[repo, "pca1"], cluster_df.loc[repo, "pca2"]),
                fontsize=5, alpha=0.7, ha="center", va="bottom",
            )

    ax.set_xlabel("PCA Component 1", fontsize=12)
    ax.set_ylabel("PCA Component 2", fontsize=12)
    ax.set_title("Natural Repo Clustering (No Quality Labels)", fontsize=14)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_clusters.pdf", dpi=150)
    plt.close(fig)


def plot_temporal_drift(drift_df: pd.DataFrame):
    """Fig E3: Temporal drift per repo."""
    print("[Fig] Temporal drift...")

    # Sort by drift magnitude
    sorted_df = drift_df.sort_values("temporal_cosine_dist", ascending=True)

    fig, ax = plt.subplots(figsize=(14, 8))
    y = range(len(sorted_df))
    colors = plt.cm.RdYlGn_r(sorted_df["temporal_cosine_dist"] /
                                sorted_df["temporal_cosine_dist"].max())

    ax.barh(y, sorted_df["temporal_cosine_dist"], color=colors, edgecolor="black",
            linewidth=0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(sorted_df.index, fontsize=6)
    ax.set_xlabel("Cosine Distance (First Half → Second Half)", fontsize=12)
    ax.set_title("How Much Has Each Repo's Commit Structure Changed?", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_drift.pdf", dpi=150)
    plt.close(fig)


def plot_cooccurrence_heatmap(lift_df: pd.DataFrame, cluster_df: pd.DataFrame):
    """Fig E4: Per-repo co-occurrence lift heatmap."""
    print("[Fig] Co-occurrence heatmap...")

    lift_cols = [c for c in lift_df.columns if c != "language"]
    # Shorten column names for readability
    short_names = []
    for c in lift_cols:
        parts = c.split("+")
        short = "+".join([p[:5] for p in parts])
        short_names.append(short)

    # Sort by cluster
    order = cluster_df.sort_values("cluster").index.tolist()
    order = [r for r in order if r in lift_df.index]

    vals = lift_df.loc[order, lift_cols].values

    fig, ax = plt.subplots(figsize=(16, 10))
    # Clip for visualization
    vmin, vmax = 0.5, 2.0
    im = ax.imshow(vals, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=90, fontsize=5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=6)

    # Cluster boundaries
    boundaries = []
    prev_c = cluster_df.loc[order[0], "cluster"]
    for i, r in enumerate(order):
        if r in cluster_df.index:
            c = cluster_df.loc[r, "cluster"]
            if c != prev_c:
                boundaries.append(i - 0.5)
                prev_c = c
    for b in boundaries:
        ax.axhline(b, color="black", linewidth=1.5)

    plt.colorbar(im, label="Lift (>1 = co-occur, <1 = anti-correlated)", shrink=0.8)
    ax.set_title("Co-occurrence Lift: How Features Relate Within Each Repo's Commits",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_cooccurrence.pdf", dpi=150)
    plt.close(fig)


def plot_correlation_dendrogram(corr_df: pd.DataFrame, cluster_df: pd.DataFrame):
    """Fig E5: Hierarchical clustering dendrogram based on correlation structure."""
    print("[Fig] Correlation dendrogram...")

    vals = corr_df.fillna(0).values
    Z = linkage(vals, method="ward")

    fig, ax = plt.subplots(figsize=(16, 6))
    # Color leaves by cluster
    colors_map = {}
    palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
               "#a65628", "#f781bf", "#999999"]
    for repo in corr_df.index:
        if repo in cluster_df.index:
            c = cluster_df.loc[repo, "cluster"]
            colors_map[repo] = palette[c % len(palette)]
        else:
            colors_map[repo] = "#000000"

    dn = dendrogram(Z, labels=corr_df.index.tolist(), ax=ax,
                    leaf_rotation=90, leaf_font_size=6)

    ax.set_title("Repo Clustering by Correlation Structure", fontsize=14)
    ax.set_ylabel("Ward Distance", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_dendrogram.pdf", dpi=150)
    plt.close(fig)


def plot_feature_shift_matrix(drift_df: pd.DataFrame):
    """Fig E6: Per-repo per-feature temporal shift matrix."""
    print("[Fig] Feature shift matrix...")

    shift_cols = [c for c in drift_df.columns if c.endswith("_shift")]
    if not shift_cols:
        print("    No shift columns found, skipping.")
        return

    # Sort by total absolute shift
    abs_shifts = drift_df[shift_cols].abs().mean(axis=1)
    order = abs_shifts.sort_values(ascending=True).index.tolist()

    vals = drift_df.loc[order, shift_cols].values
    short_names = [c.replace("_shift", "")[:12] for c in shift_cols]

    fig, ax = plt.subplots(figsize=(10, 14))
    im = ax.imshow(vals, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
    ax.set_xticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=6)
    plt.colorbar(im, label="Percentile Shift (second half median in first half dist)",
                 shrink=0.7)
    ax.set_title("How Each Feature Shifted Over Time Per Repo", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_shifts.pdf", dpi=150)
    plt.close(fig)


def plot_compass(compass_df: pd.DataFrame):
    """Fig E8: Project direction compass."""
    print("[Fig] Project direction compass...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    active = compass_df[compass_df["direction_magnitude"] > 0]
    if len(active) < 3:
        print("    Not enough active repos for compass plot")
        plt.close(fig)
        return

    # Language colors
    lang_colors = {
        "python": "#3776AB", "javascript": "#F7DF1E", "go": "#00ADD8",
        "rust": "#DEA584", "java": "#ED8B00", "cpp": "#00599C",
        "c": "#A8B9CC", "csharp": "#68217A",
    }

    # (a) Scatter vs Integration
    ax = axes[0]
    for _, row in active.iterrows():
        c = lang_colors.get(row["language"], "#888888")
        ax.scatter(row["scatter"], row["integration"], c=c, s=60,
                   edgecolors="black", linewidth=0.3, alpha=0.8)
        ax.annotate(row.name, (row["scatter"], row["integration"]),
                    fontsize=5, alpha=0.6)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Scatter (more files/commit)")
    ax.set_ylabel("Integration (more test-touching)")
    ax.set_title("(a) Scatter vs Integration")

    # (b) Maturation vs Complexity
    ax = axes[1]
    for _, row in active.iterrows():
        c = lang_colors.get(row["language"], "#888888")
        ax.scatter(row["maturation"], row["complexity"], c=c, s=60,
                   edgecolors="black", linewidth=0.3, alpha=0.8)
        ax.annotate(row.name, (row["maturation"], row["complexity"]),
                    fontsize=5, alpha=0.6)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Maturation (less pure addition)")
    ax.set_ylabel("Complexity (more bursty)")
    ax.set_title("(b) Maturation vs Complexity")

    # (c) Direction magnitude ranked
    ax = axes[2]
    sorted_c = compass_df.sort_values("direction_magnitude", ascending=True)
    y = range(len(sorted_c))
    colors = [lang_colors.get(sorted_c.iloc[i]["language"], "#888888")
              for i in range(len(sorted_c))]
    ax.barh(y, sorted_c["direction_magnitude"], color=colors,
            edgecolor="black", linewidth=0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(sorted_c.index, fontsize=5)
    ax.set_xlabel("Direction Magnitude")
    ax.set_title("(c) How Much Is Each Repo Changing?")

    fig.suptitle("Project Direction Compass — Temporal Evolution Vectors", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_compass.pdf", dpi=150)
    plt.close(fig)


def plot_correlation_fingerprint(fp_df: pd.DataFrame, corr_df: pd.DataFrame,
                                 sig_df: pd.DataFrame):
    """Fig E9: Correlation fingerprint dendrogram + most variable correlations."""
    print("[Fig] Correlation fingerprint dendrogram...")
    from scipy.cluster.hierarchy import dendrogram, linkage

    fig, axes = plt.subplots(2, 1, figsize=(16, 10),
                             gridspec_kw={"height_ratios": [3, 2]})

    # (a) Dendrogram from correlation fingerprints
    ax = axes[0]
    vals = corr_df.fillna(0).values
    Z = linkage(vals, method="ward")
    lang_colors = {
        "python": "#3776AB", "javascript": "#F7DF1E", "go": "#00ADD8",
        "rust": "#DEA584", "java": "#ED8B00", "cpp": "#00599C",
        "c": "#A8B9CC", "csharp": "#68217A",
    }
    dn = dendrogram(Z, labels=corr_df.index.tolist(), ax=ax,
                    leaf_rotation=90, leaf_font_size=6)
    ax.set_title("(a) Repo Clustering by Correlation Fingerprint", fontsize=12)
    ax.set_ylabel("Ward Distance")

    # (b) Most variable correlation pairs
    ax = axes[1]
    ranges = {}
    for col in corr_df.columns:
        ranges[col] = corr_df[col].max() - corr_df[col].min()
    top_varying = sorted(ranges.items(), key=lambda x: x[1], reverse=True)[:8]
    pair_names = [p[0].replace("corr_", "") for p in top_varying]
    pair_ranges = [p[1] for p in top_varying]

    bars = ax.barh(range(len(pair_names)), pair_ranges, color="#4C72B0", alpha=0.8)
    ax.set_yticks(range(len(pair_names)))
    ax.set_yticklabels([p[:25] for p in pair_names], fontsize=8)
    ax.set_xlabel("Range of Spearman Correlation Across Repos")
    ax.set_title("(b) Most Variable Feature Correlations", fontsize=12)
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_corr_fingerprint.pdf", dpi=150)
    plt.close(fig)


def plot_size_stratified(strat_results: dict):
    """Fig E10: Size-stratified co-occurrence lifts."""
    print("[Fig] Size-stratified co-occurrence...")
    if not strat_results:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    strata = list(strat_results.keys())
    pairs = list(strat_results[strata[0]]["lifts"].keys()) if strata else []

    x = np.arange(len(pairs))
    width = 0.8 / len(strata)
    stratum_colors = {"1_file": "#e41a1c", "2-5_files": "#377eb8", ">5_files": "#4daf4a"}

    for i, s in enumerate(strata):
        lifts = [strat_results[s]["lifts"].get(p, 1.0) for p in pairs]
        n = strat_results[s]["n"]
        ax.bar(x + i * width, lifts, width,
               label=f"{s} (n={n:,})",
               color=stratum_colors.get(s, "#888888"), alpha=0.8)

    ax.axhline(1.0, color="black", linewidth=1, linestyle="--", alpha=0.5)
    ax.set_xticks(x + width * (len(strata) - 1) / 2)
    ax.set_xticklabels([p.replace("_", "\n")[:20] for p in pairs], fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Lift (1.0 = independent)")
    ax.set_title("Co-occurrence Lifts by Commit Size — Confirming Confounders", fontsize=13)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_size_stratified.pdf", dpi=150)
    plt.close(fig)


def plot_universality(pair_data: dict):
    """Fig E12: Co-occurrence universality across repos."""
    print("[Fig] Co-occurrence universality...")

    # Sort by universality percentage
    sorted_pairs = sorted(pair_data.items(), key=lambda x: x[1]["universality_pct"], reverse=True)
    names = [p[0].replace("+", "\n+") for p in sorted_pairs]
    pcts = [p[1]["universality_pct"] for p in sorted_pairs]
    lifts = [p[1]["median_lift"] for p in sorted_pairs]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # (a) Universality bar chart
    ax = axes[0]
    colors = ["#2ca02c" if p >= 80 else "#ff7f0e" if p >= 60 else "#d62728" for p in pcts]
    ax.barh(range(len(names)), pcts, color=colors, alpha=0.8, edgecolor="black", linewidth=0.3)
    ax.axvline(80, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("% of Repos Agreeing on Direction")
    ax.set_title("(a) Co-occurrence Universality")
    ax.invert_yaxis()

    # (b) Median lift
    ax = axes[1]
    ax.barh(range(len(names)), lifts, color="#4C72B0", alpha=0.8, edgecolor="black", linewidth=0.3)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("Median Lift Across Repos")
    ax.set_title("(b) Strength of Co-occurrence")
    ax.invert_yaxis()

    fig.suptitle("Which Feature Co-occurrences Are Universal?", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_universality.pdf", dpi=150)
    plt.close(fig)


def plot_review_risk(risk_df: pd.DataFrame):
    """Fig E13: Review risk signals across repos."""
    print("[Fig] Review risk signals...")

    risk_cols = [c for c in risk_df.columns if c != "total_risk_pct"]
    sorted_risk = risk_df.sort_values("total_risk_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 10))
    x = np.arange(len(sorted_risk))
    bottom = np.zeros(len(sorted_risk))
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]

    for i, col in enumerate(risk_cols):
        vals = sorted_risk[col].values
        ax.barh(x, vals, left=bottom, color=colors[i % len(colors)], alpha=0.8,
                label=col.replace("_", " "), edgecolor="black", linewidth=0.2)
        bottom += vals

    ax.set_yticks(x)
    ax.set_yticklabels(sorted_risk.index, fontsize=6)
    ax.set_xlabel("% of Commits Flagged")
    ax.set_title("Review Risk Signals by Repo (Actionable Quality Indicators)", fontsize=13)
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_review_risk.pdf", dpi=150)
    plt.close(fig)


def plot_direction_clusters(active_df: pd.DataFrame, cluster_profiles: dict):
    """Fig E14: Direction-based repo clustering."""
    print("[Fig] Direction clusters...")

    if "dir_cluster" not in active_df.columns or len(cluster_profiles) == 0:
        return

    dims = ["scatter", "integration", "maturation", "complexity"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # (a) Scatter vs Integration colored by direction cluster
    ax = axes[0]
    cluster_colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
    for c in sorted(active_df["dir_cluster"].unique()):
        mask = active_df["dir_cluster"] == c
        dominant = cluster_profiles[c]["dominant"]
        ax.scatter(active_df.loc[mask, "scatter"], active_df.loc[mask, "integration"],
                   c=cluster_colors[c % len(cluster_colors)], s=60,
                   edgecolors="black", linewidth=0.3, alpha=0.8,
                   label=f"C{c}: {dominant}")
        for repo in active_df[mask].index:
            ax.annotate(repo, (active_df.loc[repo, "scatter"], active_df.loc[repo, "integration"]),
                        fontsize=4, alpha=0.5)

    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Scatter")
    ax.set_ylabel("Integration")
    ax.set_title("(a) How Repos Are Evolving")
    ax.legend(fontsize=7)

    # (b) Cluster profiles as radar-like bar chart
    ax = axes[1]
    n_clusters = len(cluster_profiles)
    x = np.arange(len(dims))
    width = 0.8 / n_clusters
    for c in sorted(cluster_profiles.keys()):
        vals = [cluster_profiles[c]["mean_direction"][d] for d in dims]
        ax.bar(x + c * width, vals, width, label=f"C{c} ({len(cluster_profiles[c]['repos'])} repos)",
               color=cluster_colors[c % len(cluster_colors)], alpha=0.8)

    ax.set_xticks(x + width * (n_clusters - 1) / 2)
    ax.set_xticklabels(dims, fontsize=9)
    ax.set_ylabel("Mean Spearman rho")
    ax.set_title("(b) Direction Cluster Profiles")
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.legend(fontsize=7)

    fig.suptitle("Direction-Based Repo Clustering (By How They Evolve)", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_dir_clusters.pdf", dpi=150)
    plt.close(fig)


def plot_cross_temporal_stability(stability: dict):
    """Fig E15: Cross-temporal co-occurrence stability."""
    print("[Fig] Cross-temporal stability...")
    if not stability or "pre_2023" not in stability or "post_2023" not in stability:
        return

    pre_pairs = stability["pre_2023"]["pairs"]
    post_pairs = stability["post_2023"]["pairs"]
    all_pair_keys = sorted(set(pre_pairs.keys()) | set(post_pairs.keys()))

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # (a) Pre vs Post universality percentages
    ax = axes[0]
    pre_pcts = [pre_pairs.get(k, {}).get("universality_pct", 0) for k in all_pair_keys]
    post_pcts = [post_pairs.get(k, {}).get("universality_pct", 0) for k in all_pair_keys]
    short_names = [k.replace("+", "\n+")[:25] for k in all_pair_keys]

    x = np.arange(len(all_pair_keys))
    width = 0.35
    ax.barh(x - width / 2, pre_pcts, width, label="Pre-2023", color="#377eb8", alpha=0.8)
    ax.barh(x + width / 2, post_pcts, width, label="Post-2023", color="#e41a1c", alpha=0.8)
    ax.axvline(80, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_yticks(x)
    ax.set_yticklabels(short_names, fontsize=5)
    ax.set_xlabel("% Repos Agreeing on Direction")
    ax.set_title("(a) Universality: Pre vs Post-2023")
    ax.legend(fontsize=9)
    ax.invert_yaxis()

    # (b) Stability summary
    ax = axes[1]
    stab = stability.get("stability", {})
    labels = ["Stable\nUniversals", "Gained\nPost-2023", "Lost\nPost-2023"]
    vals = [stab.get("stable_universals", 0), len(stab.get("gained", [])), len(stab.get("lost", []))]
    colors = ["#2ca02c", "#377eb8", "#d62728"]
    ax.bar(labels, vals, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Number of Pairs")
    ax.set_title("(b) Co-occurrence Stability Across Eras")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.3, str(v), ha="center", fontsize=12, fontweight="bold")

    fig.suptitle("Are Universal Co-occurrences Stable Across Eras?", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_cross_temporal.pdf", dpi=150)
    plt.close(fig)


def plot_similarity_network(network: dict, sig_df: pd.DataFrame):
    """Fig E16: Multi-layer similarity network with nearest neighbors."""
    print("[Fig] Similarity network...")
    if not network:
        return

    fig, ax = plt.subplots(figsize=(14, 10))

    lang_colors = {
        "python": "#3776AB", "javascript": "#F7DF1E", "go": "#00ADD8",
        "rust": "#DEA584", "java": "#ED8B00", "cpp": "#00599C",
        "c": "#A8B9CC", "csharp": "#68217A",
    }

    # Use PCA on distributional signatures for layout
    num_cols = [c for c in sig_df.select_dtypes(include=[np.number]).columns if c != "n_commits"]
    X = sig_df[num_cols].fillna(0).values
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(normalize(X, norm="l2", axis=1))
    repo_list = sig_df.index.tolist()
    pos = {repo: (coords[i, 0], coords[i, 1]) for i, repo in enumerate(repo_list)}

    # Draw edges (top-1 neighbor only for clarity)
    for repo, neighbors in network.items():
        if repo in pos and neighbors:
            best = neighbors[0]
            if best["repo"] in pos:
                x1, y1 = pos[repo]
                x2, y2 = pos[best["repo"]]
                alpha = max(0.1, min(0.6, (best["sim"] - 0.7) * 3))
                ax.plot([x1, x2], [y1, y2], "gray", alpha=alpha, linewidth=0.5)

    # Draw nodes
    for repo in repo_list:
        if repo in pos:
            lang = sig_df.loc[repo, "language"] if "language" in sig_df.columns else "unknown"
            c = lang_colors.get(lang, "#888888")
            ax.scatter(pos[repo][0], pos[repo][1], c=c, s=60,
                       edgecolors="black", linewidth=0.3, alpha=0.8, zorder=5)
            ax.annotate(repo, pos[repo], fontsize=5, alpha=0.6, ha="center", va="bottom")

    # Legend
    for lang, c in lang_colors.items():
        ax.scatter([], [], c=c, label=lang, s=40)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("Multi-Layer Similarity Network (40% distributional + 30% fingerprint + 30% direction)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_sim_network.pdf", dpi=150)
    plt.close(fig)


def plot_temporal_synchronization(sync_results: dict):
    """Fig E17: Temporal synchronization analysis."""
    print("[Fig] Temporal synchronization...")
    if not sync_results:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    labels = ["Positive\n(rho > 0.3)", "Neutral\n(-0.3 to 0.3)", "Negative\n(rho < -0.3)"]
    vals = [
        sync_results.get("n_positive_significant", 0),
        sync_results.get("n_neutral", 0),
        sync_results.get("n_negative_significant", 0),
    ]
    colors = ["#2ca02c", "#888888", "#d62728"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{v}\n({v / max(1, sum(vals)) * 100:.0f}%)",
                ha="center", fontsize=10)

    ax.set_ylabel("Number of Repo Pairs")
    ax.set_title(f"Temporal Synchronization: mean rho = {sync_results.get('mean_rho', 0):.3f}\n"
                 f"Repos evolve INDEPENDENTLY", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_sync.pdf", dpi=150)
    plt.close(fig)


def plot_power_law(power_law_results: dict, sig_df: pd.DataFrame):
    """Fig E18: Universal power law of commit sizes."""
    print("[Fig] Power law analysis...")
    if not power_law_results or "per_repo" not in power_law_results:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    lang_colors = {
        "python": "#3776AB", "javascript": "#F7DF1E", "go": "#00ADD8",
        "rust": "#DEA584", "java": "#ED8B00", "cpp": "#00599C",
        "c": "#A8B9CC", "csharp": "#68217A",
    }

    # (a) Distribution of alpha values
    ax = axes[0]
    alphas = list(power_law_results["per_repo"].values())
    repos = list(power_law_results["per_repo"].keys())
    lang_list = [sig_df.loc[r, "language"] if r in sig_df.index else "unknown" for r in repos]
    colors = [lang_colors.get(l, "#888888") for l in lang_list]

    sorted_idx = np.argsort(alphas)
    ax.barh(range(len(alphas)),
            [alphas[i] for i in sorted_idx],
            color=[colors[i] for i in sorted_idx],
            edgecolor="black", linewidth=0.3)
    ax.set_yticks(range(len(alphas)))
    ax.set_yticklabels([repos[i] for i in sorted_idx], fontsize=5)
    ax.axvline(2.0, color="red", linewidth=2, linestyle="--", alpha=0.7, label="Zipf's Law (alpha=2)")
    ax.set_xlabel("Pareto Tail Exponent (alpha)")
    ax.set_title("(a) Universal Power Law of Commit Sizes")
    ax.legend(fontsize=8)

    # (b) By language
    ax = axes[1]
    lang_alphas = {}
    for repo, alpha in power_law_results["per_repo"].items():
        lang = sig_df.loc[repo, "language"] if repo in sig_df.index else "unknown"
        lang_alphas.setdefault(lang, []).append(alpha)

    langs_sorted = sorted(lang_alphas.keys(), key=lambda l: np.mean(lang_alphas[l]))
    positions = range(len(langs_sorted))
    for i, lang in enumerate(langs_sorted):
        vals = lang_alphas[lang]
        c = lang_colors.get(lang, "#888888")
        parts = ax.violinplot([vals], positions=[i], showmedians=True, showextrema=True)
        for pc in parts["bodies"]:
            pc.set_facecolor(c)
            pc.set_alpha(0.7)
        parts["cmedians"].set_color("black")
        parts["cmins"].set_color("black")
        parts["cmaxes"].set_color("black")
        parts["cbars"].set_color("black")

    ax.axhline(2.0, color="red", linewidth=2, linestyle="--", alpha=0.7)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(langs_sorted, fontsize=9)
    ax.set_ylabel("Pareto Tail Exponent (alpha)")
    ax.set_title(f"(b) By Language (global alpha = {power_law_results['global_alpha_mean']:.2f}, "
                 f"CV = {power_law_results['global_alpha_cv']:.1%})")

    fig.suptitle("Commit Size Distributions Follow a Universal Power Law (alpha ~ 2.0)", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_power_law.pdf", dpi=150)
    plt.close(fig)


def plot_structural_maturity(mat_df: pd.DataFrame):
    """Fig E19: Structural maturity index."""
    print("[Fig] Structural maturity index...")
    if mat_df is None or len(mat_df) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 8))

    lang_colors = {
        "python": "#3776AB", "javascript": "#F7DF1E", "go": "#00ADD8",
        "rust": "#DEA584", "java": "#ED8B00", "cpp": "#00599C",
        "c": "#A8B9CC", "csharp": "#68217A",
    }

    # (a) Maturity index ranked
    ax = axes[0]
    sorted_m = mat_df.sort_values("maturity_index", ascending=True)
    colors = [lang_colors.get(sorted_m.iloc[i]["language"], "#888888") for i in range(len(sorted_m))]
    ax.barh(range(len(sorted_m)), sorted_m["maturity_index"], color=colors,
            edgecolor="black", linewidth=0.3)
    ax.set_yticks(range(len(sorted_m)))
    ax.set_yticklabels(sorted_m.index, fontsize=5)
    ax.set_xlabel("Structural Maturity Index")
    ax.set_title("(a) Repos Ranked by Maturity")

    # (b) Component breakdown for top and bottom 5
    ax = axes[1]
    dims = ["scatter_position", "integration_position", "maturation_position", "balance_position"]
    dim_labels = ["Scatter", "Integration", "Maturation", "Balance"]
    selected = pd.concat([mat_df.head(5), mat_df.tail(5)])
    x = np.arange(len(dims))
    width = 0.8 / len(selected)
    cmap = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(selected)))

    for i, (repo, row) in enumerate(selected.iterrows()):
        vals = [row[d] for d in dims]
        ax.bar(x + i * width, vals, width, label=repo[:12], color=cmap[i], alpha=0.8)

    ax.set_xticks(x + width * (len(selected) - 1) / 2)
    ax.set_xticklabels(dim_labels, fontsize=10)
    ax.set_ylabel("Position (0=early, 1=mature)")
    ax.set_title("(b) Component Breakdown (Top/Bottom 5)")
    ax.legend(fontsize=6, ncol=2, loc="upper right")

    fig.suptitle("Structural Maturity: Position Along Universal Evolution Trajectory", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_maturity.pdf", dpi=150)
    plt.close(fig)


def plot_stability_predictors(df: pd.DataFrame, compass_df: pd.DataFrame,
                               drift_df: pd.DataFrame, sig_df: pd.DataFrame):
    """Fig E11: What predicts structural stability?"""
    print("[Fig] Stability predictors...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    lang_colors = {
        "python": "#3776AB", "javascript": "#F7DF1E", "go": "#00ADD8",
        "rust": "#DEA584", "java": "#ED8B00", "cpp": "#00599C",
        "c": "#A8B9CC", "csharp": "#68217A",
    }

    # (a) Repo size vs temporal drift
    ax = axes[0]
    repo_sizes = df.groupby("repo").size()
    for repo in drift_df.index:
        if repo in repo_sizes.index and repo in sig_df.index:
            lang = sig_df.loc[repo, "language"]
            c = lang_colors.get(lang, "#888888")
            ax.scatter(repo_sizes[repo], drift_df.loc[repo, "temporal_cosine_dist"],
                       c=c, s=50, edgecolors="black", linewidth=0.3, alpha=0.7)
    ax.set_xlabel("Repo Size (commits)")
    ax.set_ylabel("Temporal Drift (cosine distance)")
    ax.set_title("(a) Larger Repos Are More Stable")
    ax.set_xscale("log")

    # (b) Initial test rate vs direction magnitude
    ax = axes[1]
    for repo, g in df.groupby("repo"):
        if repo not in compass_df.index or repo not in sig_df.index:
            continue
        g_sorted = g.sort_values("timestamp")
        first_q = g_sorted.head(max(len(g_sorted) // 8, 50))
        test_rate = (first_q["test_ratio"] > 0).mean()
        dir_mag = compass_df.loc[repo, "direction_magnitude"]
        lang = sig_df.loc[repo, "language"]
        c = lang_colors.get(lang, "#888888")
        ax.scatter(test_rate, dir_mag, c=c, s=50, edgecolors="black",
                   linewidth=0.3, alpha=0.7)
    ax.set_xlabel("Initial Test-Touching Rate")
    ax.set_ylabel("Direction Magnitude")
    ax.set_title("(b) Early Test Culture → Stability")

    # (c) Feature stability bar chart
    ax = axes[2]
    feat_cvs = {}
    for feat in WAVE1_FEATURES:
        per_window = df.groupby(["repo", "window"])[feat].median()
        cvs = []
        for repo in df["repo"].unique():
            try:
                vals = per_window.xs(repo, level="repo")
            except KeyError:
                continue
            if len(vals) > 3 and vals.mean() > 0:
                cvs.append(vals.std() / vals.mean())
        if cvs:
            feat_cvs[feat] = np.median(cvs)

    sorted_feats = sorted(feat_cvs.items(), key=lambda x: x[1])
    names = [f[0] for f in sorted_feats]
    cvs = [f[1] for f in sorted_feats]
    colors = ["#2ca02c" if c < 0.5 else "#ff7f0e" if c < 1.0 else "#d62728" for c in cvs]
    ax.barh(range(len(names)), cvs, color=colors, alpha=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Median CV Across Time Windows")
    ax.set_title("(c) Feature Stability Hierarchy")

    fig.suptitle("What Predicts Structural Stability?", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_evidence_stability.pdf", dpi=150)
    plt.close(fig)


def plot_summary_dashboard(sig_df: pd.DataFrame, cluster_df: pd.DataFrame,
                           drift_df: pd.DataFrame, profile_df: pd.DataFrame):
    """Fig E7: 2x2 summary dashboard."""
    print("[Fig] Summary dashboard...")

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.30)

    # (a) PCA scatter
    ax1 = fig.add_subplot(gs[0, 0])
    colors = plt.cm.Set2(np.linspace(0, 1, cluster_df["cluster"].nunique()))
    for c in sorted(cluster_df["cluster"].unique()):
        mask = cluster_df["cluster"] == c
        ax1.scatter(
            cluster_df.loc[mask, "pca1"],
            cluster_df.loc[mask, "pca2"],
            c=[colors[c]], label=f"Cluster {c}",
            s=40, alpha=0.8, edgecolors="black", linewidth=0.3,
        )
    ax1.set_xlabel("PCA 1")
    ax1.set_ylabel("PCA 2")
    ax1.set_title("(a) Natural Repo Clusters")
    ax1.legend(fontsize=7, loc="upper right")

    # (b) Drift distribution
    ax2 = fig.add_subplot(gs[0, 1])
    if "temporal_cosine_dist" in drift_df.columns:
        for c in sorted(cluster_df["cluster"].unique()):
            repos_c = cluster_df[cluster_df["cluster"] == c].index
            drifts = drift_df.loc[drift_df.index.isin(repos_c), "temporal_cosine_dist"]
            ax2.boxplot(drifts.dropna(), positions=[c], widths=0.6)
        ax2.set_xlabel("Cluster")
        ax2.set_ylabel("Cosine Distance (1st → 2nd half)")
        ax2.set_title("(b) Temporal Drift by Cluster")

    # (c) Cluster profile: effect sizes
    ax3 = fig.add_subplot(gs[1, 0])
    n_clusters = len(profile_df)
    x = np.arange(len(WAVE1_FEATURES))
    width = 0.8 / n_clusters
    for i, (_, row) in enumerate(profile_df.iterrows()):
        effects = [row[f"{f}_effect"] for f in WAVE1_FEATURES]
        ax3.bar(x + i * width, effects, width, label=f"Cluster {int(row['cluster'])}")
    ax3.set_xticks(x + width * (n_clusters - 1) / 2)
    ax3.set_xticklabels([f[:8] for f in WAVE1_FEATURES], rotation=45, ha="right", fontsize=7)
    ax3.set_ylabel("Effect Size (vs rest)")
    ax3.set_title("(c) What Distinguishes Each Cluster")
    ax3.legend(fontsize=7)
    ax3.axhline(0, color="black", linewidth=0.5, linestyle="--")

    # (d) Language composition per cluster
    ax4 = fig.add_subplot(gs[1, 1])
    lang_counts = cluster_df.groupby(["cluster", "language"]).size().unstack(fill_value=0)
    lang_counts.plot(kind="bar", stacked=True, ax=ax4, colormap="tab20")
    ax4.set_xlabel("Cluster")
    ax4.set_ylabel("Number of Repos")
    ax4.set_title("(d) Language Mix Per Cluster")
    ax4.legend(fontsize=6, ncol=2, loc="upper right")

    fig.savefig(FIGURES_DIR / "fig_evidence_dashboard.pdf", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 10. Save Results
# ---------------------------------------------------------------------------
def save_results(sig_df, cos_df, lift_df, corr_df, drift_df,
                 cluster_df, profile_df, all_results,
                 fp_df=None, compass_df=None, strat_results=None,
                 cross_temporal=None, sim_network=None,
                 sync_results=None, dir_risk=None,
                 power_law_results=None, maturity_df=None):
    """Save all analysis results as JSON + CSV for reproducibility."""
    print("\n[10] Saving results...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sig_df.to_csv(RESULTS_DIR / "distributional_signatures.csv")
    cos_df.to_csv(RESULTS_DIR / "cosine_similarity.csv")
    lift_df.to_csv(RESULTS_DIR / "cooccurrence_lifts.csv")
    corr_df.to_csv(RESULTS_DIR / "correlation_structure.csv")
    drift_df.to_csv(RESULTS_DIR / "temporal_drift.csv")
    cluster_df.to_csv(RESULTS_DIR / "natural_clusters.csv")
    profile_df.to_csv(RESULTS_DIR / "cluster_profiles.csv")

    if fp_df is not None:
        fp_df.to_csv(RESULTS_DIR / "correlation_fingerprints.csv")
    if compass_df is not None:
        compass_df.to_csv(RESULTS_DIR / "project_compass.csv")
    if sim_network is not None:
        with open(RESULTS_DIR / "similarity_network.json", "w") as f:
            json.dump(sim_network, f, indent=2)
    if maturity_df is not None:
        maturity_df.to_csv(RESULTS_DIR / "structural_maturity.csv")

    # Summary JSON
    cos_triu = cos_df.values[np.triu_indices_from(cos_df.values, k=1)]
    summary = {
        "n_repos": len(sig_df),
        "n_commits": int(sig_df["n_commits"].sum()),
        "best_k": int(cluster_df["cluster"].nunique()),
        "best_silhouette": float(all_results[cluster_df["cluster"].nunique()]["silhouette"]),
        "cosine_sim_mean": float(cos_triu.mean()),
        "cosine_sim_std": float(cos_triu.std()),
        "clusters": {},
    }

    if fp_df is not None:
        fp_triu = fp_df.values[np.triu_indices_from(fp_df.values, k=1)]
        summary["corr_fingerprint_sim_mean"] = float(fp_triu.mean())
        summary["corr_fingerprint_sim_std"] = float(fp_triu.std())

    if compass_df is not None:
        active = compass_df[compass_df["direction_magnitude"] > 0]
        summary["compass"] = {
            "n_active_repos": len(active),
            "n_stationary_repos": len(compass_df) - len(active),
            "mean_direction_magnitude": float(active["direction_magnitude"].mean()) if len(active) > 0 else 0,
            "top_movers": {
                repo: float(row["direction_magnitude"])
                for repo, row in compass_df.nlargest(5, "direction_magnitude").iterrows()
            },
        }

    if strat_results is not None:
        summary["size_stratified_cooccurrence"] = strat_results

    if cross_temporal is not None:
        summary["cross_temporal_stability"] = {
            "pre_2023_universals": cross_temporal.get("pre_2023", {}).get("n_universal", 0),
            "post_2023_universals": cross_temporal.get("post_2023", {}).get("n_universal", 0),
            "stable_universals": cross_temporal.get("stability", {}).get("stable_universals", 0),
        }

    if sync_results is not None:
        summary["temporal_synchronization"] = sync_results

    if dir_risk is not None:
        summary["direction_risk_interplay"] = {
            k: v for k, v in dir_risk.items()
            if k != "magnitude_risk_correlation"
        }
        if "magnitude_risk_correlation" in dir_risk:
            summary["direction_risk_interplay"]["magnitude_risk_correlation"] = dir_risk["magnitude_risk_correlation"]

    if power_law_results is not None:
        summary["power_law"] = {
            "global_alpha_mean": power_law_results["global_alpha_mean"],
            "global_alpha_std": power_law_results["global_alpha_std"],
            "global_alpha_cv": power_law_results["global_alpha_cv"],
            "language_eta2": power_law_results["language_eta2"],
        }

    if maturity_df is not None:
        summary["maturity"] = {
            "mean": round(float(maturity_df["maturity_index"].mean()), 3),
            "std": round(float(maturity_df["maturity_index"].std()), 3),
            "most_mature": maturity_df.index[0],
            "least_mature": maturity_df.index[-1],
        }

    for c in sorted(cluster_df["cluster"].unique()):
        repos_c = cluster_df[cluster_df["cluster"] == c].index.tolist()
        summary["clusters"][str(c)] = {
            "n_repos": len(repos_c),
            "repos": repos_c,
            "languages": {k: int(v) for k, v in cluster_df.loc[repos_c, "language"].value_counts().items()},
        }

    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"    Results saved to {RESULTS_DIR}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Evidence-Based Structural Analysis of 59 Repositories")
    print("=" * 70)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    # Core analyses
    sig_df = compute_distributional_signatures(df)
    cos_df = compute_repo_cosine_similarity(sig_df)
    global_lifts, lift_df = compute_cooccurrence_lifts(df)
    corr_df = compute_correlation_structure(df)

    # Higher-level analyses (iteration 2+)
    fp_df = compute_correlation_fingerprints(corr_df, sig_df)
    strat_results = compute_size_stratified_cooccurrence(df)
    compass_df = compute_project_compass(df, sig_df)
    stability_results = compute_stability_predictors(df, compass_df, sig_df)

    # Iteration 4: universality, anomalies, review risk, direction clustering
    universality = compute_cooccurrence_universality(df)
    anomaly_stats = compute_anomaly_scores(df)
    risk_df = compute_review_risk_signals(df)
    active_dir_df, dir_cluster_profiles = compute_direction_clusters(compass_df)

    # Iteration 5: cross-temporal stability, similarity network, synchronization, direction×risk
    cross_temporal = compute_cross_temporal_stability(df)
    sim_network = compute_similarity_network(sig_df, fp_df, compass_df)
    sync_results = compute_temporal_synchronization(df)
    dir_risk = compute_direction_risk_interplay(active_dir_df, dir_cluster_profiles, risk_df)

    # Iteration 7: power law, language deviations, structural maturity
    power_law_results = compute_power_law_analysis(df)
    lang_cooccurrence = compute_language_cooccurrence_deviation(df)
    maturity_df = compute_structural_maturity(df, compass_df)

    drift_df = compute_temporal_drift(df)
    cluster_df, all_results = find_natural_clusters(sig_df, corr_df, lift_df)
    profile_df = compute_cluster_profiles(df, cluster_df, sig_df)

    # Figures
    plot_cosine_heatmap(cos_df, cluster_df)
    plot_cluster_scatter(cluster_df, sig_df)
    plot_temporal_drift(drift_df)
    plot_cooccurrence_heatmap(lift_df, cluster_df)
    plot_correlation_dendrogram(corr_df, cluster_df)
    plot_feature_shift_matrix(drift_df)
    plot_summary_dashboard(sig_df, cluster_df, drift_df, profile_df)
    plot_compass(compass_df)
    plot_correlation_fingerprint(fp_df, corr_df, sig_df)
    plot_size_stratified(strat_results)
    plot_universality(universality)
    plot_review_risk(risk_df)
    plot_direction_clusters(active_dir_df, dir_cluster_profiles)
    plot_cross_temporal_stability(cross_temporal)
    plot_similarity_network(sim_network, sig_df)
    plot_temporal_synchronization(sync_results)
    plot_stability_predictors(df, compass_df, drift_df, sig_df)
    plot_power_law(power_law_results, sig_df)
    plot_structural_maturity(maturity_df)

    # Save
    save_results(sig_df, cos_df, lift_df, corr_df, drift_df,
                 cluster_df, profile_df, all_results,
                 fp_df, compass_df, strat_results,
                 cross_temporal, sim_network, sync_results, dir_risk,
                 power_law_results, maturity_df)

    print("\n" + "=" * 70)
    print("DONE — All evidence-based analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
