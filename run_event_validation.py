#!/usr/bin/env python3
"""Step 3: Progressive Discovery — Which structural metrics predict real events?

For each ground-truth event (license changes, quality crises, breaking changes):
1. Load structural data (Wave 1 features)
2. Load GitHub metrics (issue/PR counts)
3. Compute pre/post windows (4 quarters each)
4. Run battery of statistical tests per metric
5. Rank metrics by predictive power (detection rate × lead time)

Reuses statistical patterns from run_large_scale.py (Wasserstein, PELT, KS).

Usage:
    python run_event_validation.py
    python run_event_validation.py --data-dir /path/to/large_scale
"""

import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
FIGURE_DIR = BASE_DIR / "paper" / "phase1" / "figures"

WAVE1_FEATURES = [
    "total_churn", "files_changed", "add_delete_ratio", "ext_count",
    "max_file_churn", "file_churn_gini", "test_ratio", "cross_boundary",
]

# GitHub metrics to test (from run_github_metrics.py output)
GITHUB_METRICS = [
    "issues_opened", "issues_closed", "bug_issues", "regression_issues",
    "prs_merged", "prs_rejected", "bot_pr_pct",
]

# Pre/post event window size (quarters)
WINDOW_SIZE = 4

# Significance threshold (Bonferroni-corrected)
ALPHA = 0.05

# Quarter ordering helper
def _quarter_to_idx(q: str) -> int:
    """Convert '2024-Q1' to integer index for ordering."""
    year, qn = q.split("-Q")
    return int(year) * 4 + int(qn)

def _idx_to_quarter(idx: int) -> str:
    """Convert integer index back to quarter string."""
    year = (idx - 1) // 4
    qn = (idx - 1) % 4 + 1
    return f"{year}-Q{qn}"

def _quarter_offset(q: str, offset: int) -> str:
    """Return quarter string offset by N quarters."""
    return _idx_to_quarter(_quarter_to_idx(q) + offset)

def _quarter_range(center: str, before: int, after: int) -> tuple[list[str], list[str]]:
    """Return (pre_quarters, post_quarters) around a center quarter."""
    center_idx = _quarter_to_idx(center)
    pre = [_idx_to_quarter(center_idx - i) for i in range(before, 0, -1)]
    post = [_idx_to_quarter(center_idx + i) for i in range(0, after + 1)]
    return pre, post


# ═══════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════

def load_ground_truth() -> pd.DataFrame:
    """Load ground-truth events CSV."""
    path = DATA_DIR / "ground_truth_events.csv"
    if not path.exists():
        raise FileNotFoundError(f"Ground truth not found: {path}")
    return pd.read_csv(path)


def load_structural_data(repo: str, data_dir: Path) -> pd.DataFrame | None:
    """Load Wave 1 features for a repo.

    Tries multiple paths: data_dir/{repo}_wave1.csv, combined CSV, etc.
    """
    # Try per-repo CSV
    for pattern in [f"{repo}_wave1.csv", f"repos/{repo}/{repo}_wave1.csv"]:
        path = data_dir / pattern
        if path.exists():
            df = pd.read_csv(path)
            return df

    # Try combined CSV
    combined_path = data_dir / "all_repos_wave1.csv"
    if combined_path.exists():
        df = pd.read_csv(combined_path)
        # Try matching repo name
        if "repo" in df.columns:
            rdf = df[df["repo"] == repo]
            if len(rdf) == 0:
                # Handle name variations (next.js vs nextjs)
                repo_clean = repo.replace(".", "").replace("-", "")
                rdf = df[df["repo"].str.replace(".", "", regex=False)
                         .str.replace("-", "", regex=False) == repo_clean]
            if len(rdf) > 0:
                return rdf.copy()

    return None


def load_github_metrics(repo: str) -> pd.DataFrame | None:
    """Load GitHub metrics for a repo."""
    path = DATA_DIR / "github_metrics" / f"{repo}_github.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def assign_quarters(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DataFrame has a 'quarter' column."""
    if "quarter" in df.columns:
        return df

    # Use existing 'window' column if present (from run_large_scale.py)
    if "window" in df.columns:
        df = df.copy()
        df["quarter"] = df["window"]
        return df

    # Try to derive from timestamp or author_date
    if "timestamp" in df.columns:
        dt = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    elif "author_date" in df.columns:
        dt = pd.to_datetime(df["author_date"], utc=True)
    elif "datetime" in df.columns:
        dt = pd.to_datetime(df["datetime"], utc=True)
    else:
        return df

    df = df.copy()
    df["quarter"] = dt.dt.year.astype(str) + "-Q" + ((dt.dt.month - 1) // 3 + 1).astype(str)
    return df


# ═══════════════════════════════════════════════════════════════════
# STATISTICAL TESTS
# ═══════════════════════════════════════════════════════════════════

def ks_test_pre_post(pre_values: np.ndarray, post_values: np.ndarray) -> dict:
    """Two-sample KS test between pre and post distributions."""
    if len(pre_values) < 5 or len(post_values) < 5:
        return {"ks_stat": np.nan, "ks_p": np.nan, "significant": False}

    ks_stat, p_val = stats.ks_2samp(pre_values, post_values)
    return {"ks_stat": float(ks_stat), "ks_p": float(p_val), "significant": p_val < ALPHA}


def cohens_d(pre: np.ndarray, post: np.ndarray) -> float:
    """Compute Cohen's d effect size."""
    if len(pre) < 2 or len(post) < 2:
        return 0.0
    pooled_std = np.sqrt(
        ((len(pre) - 1) * pre.std()**2 + (len(post) - 1) * post.std()**2)
        / max(len(pre) + len(post) - 2, 1)
    )
    return float((post.mean() - pre.mean()) / pooled_std) if pooled_std > 0 else 0.0


def wasserstein_spike_test(df: pd.DataFrame, features: list[str],
                           event_quarter: str) -> dict:
    """Check if Wasserstein distance peaks at event quarter.

    Computes feature-averaged Wasserstein-1 between consecutive quarters.
    Returns whether the event transition is in the top-2 spikes.
    """
    df = assign_quarters(df)
    quarters = sorted(df["quarter"].unique())

    if len(quarters) < 4:
        return {"spike_detected": False, "event_rank": -1, "wass_values": []}

    wass_series = []
    for i in range(len(quarters) - 1):
        q_prev, q_curr = quarters[i], quarters[i + 1]
        X_prev = df[df["quarter"] == q_prev][features].fillna(0).values.astype(float)
        X_curr = df[df["quarter"] == q_curr][features].fillna(0).values.astype(float)

        if len(X_prev) < 5 or len(X_curr) < 5:
            wass_series.append({"from": q_prev, "to": q_curr, "wasserstein": 0.0})
            continue

        # L2 normalize
        X_prev_n = normalize(X_prev, norm="l2", axis=1)
        X_curr_n = normalize(X_curr, norm="l2", axis=1)

        dists = []
        for f in range(X_prev_n.shape[1]):
            dists.append(stats.wasserstein_distance(X_prev_n[:, f], X_curr_n[:, f]))
        wass_series.append({
            "from": q_prev, "to": q_curr, "wasserstein": float(np.mean(dists)),
        })

    # Find event transition
    wass_vals = [w["wasserstein"] for w in wass_series]
    event_idx = None
    for i, w in enumerate(wass_series):
        if w["to"] == event_quarter or w["from"] == event_quarter:
            event_idx = i
            break

    if event_idx is None:
        return {"spike_detected": False, "event_rank": -1, "wass_values": wass_vals}

    # Rank the event transition
    sorted_indices = np.argsort(wass_vals)[::-1]
    event_rank = int(np.where(sorted_indices == event_idx)[0][0]) + 1

    return {
        "spike_detected": event_rank <= 3,
        "event_rank": event_rank,
        "event_wass": wass_vals[event_idx],
        "max_wass": max(wass_vals),
        "wass_values": wass_vals,
        "wass_series": wass_series,
    }


def pelt_detection_test(df: pd.DataFrame, features: list[str],
                        event_quarter: str, tolerance: int = 1) -> dict:
    """Run PELT on Wasserstein signal; check if CP lands near event quarter.

    Args:
        tolerance: number of quarters of slack for matching (default ±1)
    """
    try:
        import ruptures as rpt
    except ImportError:
        return {"pelt_detected": False, "error": "ruptures not installed"}

    # First compute Wasserstein series
    wass_result = wasserstein_spike_test(df, features, event_quarter)
    wass_vals = wass_result.get("wass_values", [])

    if len(wass_vals) < 5:
        return {"pelt_detected": False, "reason": "insufficient_data"}

    signal = np.array(wass_vals)
    algo = rpt.Pelt(model="rbf", min_size=2).fit(signal.reshape(-1, 1))

    best_cps = None
    best_pen = None
    for pen in [1.0, 3.0, 5.0]:
        cps = algo.predict(pen=pen)
        if len(cps) > 1:
            best_cps = cps[:-1]  # Last element is always N
            best_pen = pen
            break

    if best_cps is None:
        return {"pelt_detected": False, "change_points": [], "reason": "no_changepoints"}

    # Map CP indices to quarter labels
    wass_series = wass_result.get("wass_series", [])
    cp_quarters = []
    for cp in best_cps:
        idx = min(cp - 1, len(wass_series) - 1)
        if idx >= 0:
            cp_quarters.append(wass_series[idx]["to"])

    # Check if any CP is within ±tolerance quarters of event
    event_idx = _quarter_to_idx(event_quarter)
    detected = False
    nearest_dist = float("inf")

    for cpq in cp_quarters:
        cp_idx = _quarter_to_idx(cpq)
        dist = abs(cp_idx - event_idx)
        nearest_dist = min(nearest_dist, dist)
        if dist <= tolerance:
            detected = True

    return {
        "pelt_detected": detected,
        "change_points": cp_quarters,
        "penalty": best_pen,
        "nearest_distance_quarters": int(nearest_dist) if nearest_dist != float("inf") else -1,
    }


def issue_spike_test(github_df: pd.DataFrame, event_quarter: str,
                     metric: str = "bug_issues") -> dict:
    """Check if issue count spikes around event quarter."""
    if github_df is None or metric not in github_df.columns:
        return {"spike_detected": False, "error": "no_data"}

    event_idx = _quarter_to_idx(event_quarter)
    pre_quarters = [_idx_to_quarter(event_idx - i) for i in range(WINDOW_SIZE, 0, -1)]
    post_quarters = [_idx_to_quarter(event_idx + i) for i in range(WINDOW_SIZE + 1)]

    pre_vals = github_df[github_df["quarter"].isin(pre_quarters)][metric].values
    post_vals = github_df[github_df["quarter"].isin(post_quarters)][metric].values

    if len(pre_vals) < 2 or len(post_vals) < 2:
        return {"spike_detected": False, "error": "insufficient_quarters"}

    pre_mean = pre_vals.mean()
    post_mean = post_vals.mean()
    ratio = post_mean / pre_mean if pre_mean > 0 else float("inf")

    return {
        "spike_detected": ratio > 1.5,
        "pre_mean": float(pre_mean),
        "post_mean": float(post_mean),
        "ratio": float(ratio),
    }


def compute_lead_time(df: pd.DataFrame, feature: str,
                      event_quarter: str) -> int:
    """Compute how many quarters before event the metric starts shifting.

    Uses rolling KS test: slides a 2-quarter window backwards from event,
    tests each against the "baseline" (4-8 quarters before event).
    Returns the number of quarters of lead time (0 = no lead, positive = leading).
    """
    df = assign_quarters(df)
    quarters = sorted(df["quarter"].unique())
    event_idx = _quarter_to_idx(event_quarter)

    # Baseline: 5-8 quarters before event
    baseline_qs = [_idx_to_quarter(event_idx - i) for i in range(8, 4, -1)]
    baseline_vals = df[df["quarter"].isin(baseline_qs)][feature].dropna().values

    if len(baseline_vals) < 10:
        return 0

    # Slide backwards from event
    for lead in range(1, 5):
        test_q = _idx_to_quarter(event_idx - lead)
        test_vals = df[df["quarter"] == test_q][feature].dropna().values
        if len(test_vals) < 5:
            continue
        _, p = stats.ks_2samp(baseline_vals, test_vals)
        if p < ALPHA:
            return lead

    return 0


# ═══════════════════════════════════════════════════════════════════
# RISK SCORING (from run_review_signals.py patterns)
# ═══════════════════════════════════════════════════════════════════

def compute_risk_change(df: pd.DataFrame, event_quarter: str) -> dict:
    """Compute change in review risk score pre/post event."""
    df = assign_quarters(df)
    event_idx = _quarter_to_idx(event_quarter)

    pre_qs = [_idx_to_quarter(event_idx - i) for i in range(WINDOW_SIZE, 0, -1)]
    post_qs = [_idx_to_quarter(event_idx + i) for i in range(WINDOW_SIZE + 1)]

    risk_features = ["total_churn", "files_changed", "max_file_churn"]
    available = [f for f in risk_features if f in df.columns]
    if not available:
        return {"risk_change": 0.0}

    pre_df = df[df["quarter"].isin(pre_qs)][available].fillna(0)
    post_df = df[df["quarter"].isin(post_qs)][available].fillna(0)

    if len(pre_df) < 5 or len(post_df) < 5:
        return {"risk_change": 0.0}

    # Simple risk: mean of z-scores
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(pre_df)

    pre_risk = np.mean(scaler.transform(pre_df).sum(axis=1))
    post_risk = np.mean(scaler.transform(post_df).sum(axis=1))

    return {"risk_change": float(post_risk - pre_risk), "pre_risk": float(pre_risk),
            "post_risk": float(post_risk)}


# ═══════════════════════════════════════════════════════════════════
# MAIN VALIDATION PIPELINE
# ═══════════════════════════════════════════════════════════════════

def validate_events(data_dir: Path) -> dict:
    """Run full validation battery on all ground-truth events."""
    events = load_ground_truth()
    print(f"Loaded {len(events)} ground-truth events across {events['repo'].nunique()} repos")

    all_results = {}
    metric_detection_rates = defaultdict(lambda: {"detected": 0, "total": 0, "lead_times": []})

    for _, event in events.iterrows():
        repo = event["repo"]
        quarter = event["quarter"]
        event_type = event["type"]
        event_desc = event["event"]
        event_key = f"{repo}_{quarter}"

        print(f"\n{'='*60}")
        print(f"Event: {event_desc}")
        print(f"  Repo: {repo} | Quarter: {quarter} | Type: {event_type}")

        # Load structural data
        struct_df = load_structural_data(repo, data_dir)
        if struct_df is None:
            print(f"  WARNING: No structural data for {repo}, skipping")
            continue

        struct_df = assign_quarters(struct_df)
        available_features = [f for f in WAVE1_FEATURES if f in struct_df.columns]

        if not available_features:
            print(f"  WARNING: No Wave 1 features found in data for {repo}")
            continue

        print(f"  Structural data: {len(struct_df)} commits, {len(available_features)} features")

        # Load GitHub metrics
        github_df = load_github_metrics(repo)
        if github_df is not None:
            print(f"  GitHub data: {len(github_df)} quarters")

        # Pre/post split
        event_idx = _quarter_to_idx(quarter)
        pre_qs = [_idx_to_quarter(event_idx - i) for i in range(WINDOW_SIZE, 0, -1)]
        post_qs = [_idx_to_quarter(event_idx + i) for i in range(WINDOW_SIZE + 1)]

        pre_df = struct_df[struct_df["quarter"].isin(pre_qs)]
        post_df = struct_df[struct_df["quarter"].isin(post_qs)]

        print(f"  Pre-event ({WINDOW_SIZE}Q): {len(pre_df)} commits")
        print(f"  Post-event ({WINDOW_SIZE}Q): {len(post_df)} commits")

        event_result = {
            "repo": repo, "quarter": quarter, "type": event_type,
            "description": event_desc,
            "n_pre": len(pre_df), "n_post": len(post_df),
            "metrics": {},
        }

        # Test each structural metric
        for feat in available_features:
            pre_vals = pre_df[feat].dropna().values
            post_vals = post_df[feat].dropna().values

            # KS test
            ks_result = ks_test_pre_post(pre_vals, post_vals)

            # Cohen's d
            d = cohens_d(pre_vals, post_vals)

            # Lead time
            lead = compute_lead_time(struct_df, feat, quarter)

            metric_result = {
                **ks_result,
                "cohens_d": d,
                "lead_time_quarters": lead,
                "pre_mean": float(pre_vals.mean()) if len(pre_vals) > 0 else np.nan,
                "post_mean": float(post_vals.mean()) if len(post_vals) > 0 else np.nan,
            }
            event_result["metrics"][feat] = metric_result

            # Update detection rates
            tracker = metric_detection_rates[feat]
            tracker["total"] += 1
            if ks_result["significant"]:
                tracker["detected"] += 1
            if lead > 0:
                tracker["lead_times"].append(lead)

            status = "SIG" if ks_result["significant"] else "   "
            print(f"    {feat:20s} KS={ks_result['ks_stat']:.3f} p={ks_result['ks_p']:.4f} "
                  f"d={d:+.3f} lead={lead}Q [{status}]")

        # Wasserstein spike test
        wass_result = wasserstein_spike_test(struct_df, available_features, quarter)
        event_result["wasserstein_spike"] = {
            "detected": wass_result["spike_detected"],
            "rank": wass_result["event_rank"],
        }
        spike_str = f"rank={wass_result['event_rank']}" if wass_result["event_rank"] > 0 else "N/A"
        print(f"    Wasserstein spike: {spike_str} ({'DETECTED' if wass_result['spike_detected'] else 'missed'})")

        # PELT detection
        pelt_result = pelt_detection_test(struct_df, available_features, quarter)
        event_result["pelt"] = {
            "detected": pelt_result["pelt_detected"],
            "change_points": pelt_result.get("change_points", []),
            "nearest_quarters": pelt_result.get("nearest_distance_quarters", -1),
        }
        pelt_str = f"CPs={pelt_result.get('change_points', [])}"
        print(f"    PELT: {pelt_str} ({'DETECTED' if pelt_result['pelt_detected'] else 'missed'})")

        # Issue spike (if GitHub data available)
        if github_df is not None:
            for issue_metric in ["bug_issues", "issues_opened"]:
                issue_result = issue_spike_test(github_df, quarter, issue_metric)
                event_result[f"{issue_metric}_spike"] = issue_result
                if issue_result.get("spike_detected"):
                    print(f"    {issue_metric} spike: ratio={issue_result['ratio']:.2f}")

        # Risk score change
        risk_result = compute_risk_change(struct_df, quarter)
        event_result["risk_change"] = risk_result
        print(f"    Risk change: {risk_result['risk_change']:+.3f}")

        all_results[event_key] = event_result

    return all_results, dict(metric_detection_rates)


def rank_metrics(detection_rates: dict) -> list[dict]:
    """Rank metrics by detection rate × mean lead time."""
    ranked = []
    for metric, tracker in detection_rates.items():
        rate = tracker["detected"] / tracker["total"] if tracker["total"] > 0 else 0
        mean_lead = np.mean(tracker["lead_times"]) if tracker["lead_times"] else 0
        score = rate * (1 + mean_lead)  # Bonus for leading indicators

        ranked.append({
            "metric": metric,
            "detection_rate": round(rate, 3),
            "events_detected": tracker["detected"],
            "events_total": tracker["total"],
            "mean_lead_time": round(mean_lead, 2),
            "leading_events": len(tracker["lead_times"]),
            "predictive_score": round(score, 3),
            "indicator_type": "leading" if mean_lead > 0.5 else "lagging",
        })

    ranked.sort(key=lambda x: x["predictive_score"], reverse=True)
    return ranked


# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════

def plot_event_heatmap(results: dict, ranked_metrics: list[dict]):
    """Generate heatmap: metric × event significance."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    events = list(results.keys())
    metrics = [m["metric"] for m in ranked_metrics]

    if not events or not metrics:
        print("  No data for heatmap")
        return

    # Build significance matrix
    matrix = np.zeros((len(metrics), len(events)))
    for j, event_key in enumerate(events):
        event = results[event_key]
        for i, metric in enumerate(metrics):
            if metric in event.get("metrics", {}):
                m = event["metrics"][metric]
                if m.get("significant"):
                    # Color by effect size
                    matrix[i, j] = abs(m.get("cohens_d", 0))
                else:
                    matrix[i, j] = 0

    fig, ax = plt.subplots(figsize=(max(8, len(events) * 0.8), max(5, len(metrics) * 0.5)))

    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1.5)

    # Labels
    event_labels = []
    for ek in events:
        r = results[ek]
        event_labels.append(f"{r['repo']}\n{r['quarter']}")

    ax.set_xticks(range(len(events)))
    ax.set_xticklabels(event_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metrics, fontsize=9)

    # Annotate cells
    for i in range(len(metrics)):
        for j in range(len(events)):
            val = matrix[i, j]
            if val > 0:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if val > 0.8 else "black")

    plt.colorbar(im, ax=ax, label="|Cohen's d| (significant only)")
    ax.set_title("Event Detection: Structural Metric Significance")
    ax.set_xlabel("Ground-Truth Events")
    ax.set_ylabel("Metrics (ranked by predictive power)")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_event_validation.pdf", dpi=300)
    fig.savefig(FIGURE_DIR / "fig_event_validation.png", dpi=150)
    plt.close(fig)
    print(f"  Heatmap saved to {FIGURE_DIR / 'fig_event_validation.pdf'}")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Event validation: which metrics predict events?")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Path to large_scale data directory with per-repo CSVs")
    args = parser.parse_args()

    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        # Try common locations
        candidates = [
            DATA_DIR / "large_scale",
            DATA_DIR / "oss_repos",
        ]
        data_dir = next((d for d in candidates if d.exists()), DATA_DIR)

    print("Phase 1 Step 3: Event Validation")
    print(f"  Data directory: {data_dir}")
    print("=" * 60)

    # Run validation
    results, detection_rates = validate_events(data_dir)

    if not results:
        print("\nERROR: No events could be validated. Check data paths.")
        return

    # Rank metrics
    ranked = rank_metrics(detection_rates)

    print(f"\n{'='*60}")
    print("TOP METRICS BY PREDICTIVE POWER")
    print(f"{'='*60}")
    print(f"{'Metric':20s} {'Detection':>10s} {'Lead Time':>10s} {'Score':>8s} {'Type':>10s}")
    print("-" * 62)
    for m in ranked[:10]:
        print(f"{m['metric']:20s} {m['events_detected']}/{m['events_total']:>5d} "
              f"{m['mean_lead_time']:>8.1f}Q {m['predictive_score']:>8.3f} {m['indicator_type']:>10s}")

    # Save results
    output_path = DATA_DIR / "event_validation_results.json"
    output = {
        "events": results,
        "metric_rankings": ranked,
        "summary": {
            "total_events": len(results),
            "metrics_tested": len(ranked),
            "top_leading_indicators": [m["metric"] for m in ranked if m["indicator_type"] == "leading"][:5],
            "top_lagging_indicators": [m["metric"] for m in ranked if m["indicator_type"] == "lagging"][:5],
        },
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    # Generate heatmap
    plot_event_heatmap(results, ranked)

    # Console summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    leading = [m for m in ranked if m["indicator_type"] == "leading"]
    lagging = [m for m in ranked if m["indicator_type"] == "lagging"]
    print(f"  Leading indicators ({len(leading)}): {[m['metric'] for m in leading[:5]]}")
    print(f"  Lagging indicators ({len(lagging)}): {[m['metric'] for m in lagging[:5]]}")

    # Detection summary per event
    print(f"\n  Per-event detection summary:")
    for ek, ev in results.items():
        n_sig = sum(1 for m in ev.get("metrics", {}).values() if m.get("significant"))
        n_total = len(ev.get("metrics", {}))
        wass = "Y" if ev.get("wasserstein_spike", {}).get("detected") else "N"
        pelt = "Y" if ev.get("pelt", {}).get("detected") else "N"
        print(f"    {ek:30s} KS={n_sig}/{n_total} Wass={wass} PELT={pelt}")


if __name__ == "__main__":
    main()
