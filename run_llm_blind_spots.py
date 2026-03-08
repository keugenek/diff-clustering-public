#!/usr/bin/env python3
"""Step 4: LLM Blind Spots — What structural smells don't LLMs fix?

After Step 3 identifies predictive metrics, this script asks:
do these metrics improve in the LLM era (post-2023) or not?

Splits repos into "event repos" (10) and "clean repos" (49),
then measures pre/post-2023 effect sizes on clean repos to isolate
LLM impact from confounding events.

Usage:
    python run_llm_blind_spots.py
    python run_llm_blind_spots.py --data-dir /path/to/large_scale
"""

import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
FIGURE_DIR = BASE_DIR / "paper" / "phase1" / "figures"

ERA_BOUNDARY_TS = 1672531200  # 2023-01-01 UTC

WAVE1_FEATURES = [
    "total_churn", "files_changed", "add_delete_ratio", "ext_count",
    "max_file_churn", "file_churn_gini", "test_ratio", "cross_boundary",
]

# Repos with ground-truth events (exclude from LLM impact analysis)
EVENT_REPOS = {
    "redis", "elasticsearch", "terraform", "next.js", "nextjs",
    "deno", "react", "go", "pytorch", "grafana", "rust",
}

# AI co-author patterns (from config.py)
AI_COAUTHOR_PATTERNS = [
    "copilot", "claude", "anthropic", "openai", "cursor",
    "codeium", "github-copilot", "ai-assistant",
]

# Bot patterns
BOT_PATTERNS = [
    "dependabot", "renovate", "github-actions", "snyk", "[bot]",
    "greenkeeper", "depfu", "imgbot", "codecov", "mergify",
]

# Effect size thresholds
SMALL_EFFECT = 0.2
MODERATE_EFFECT = 0.5


# ═══════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════

def load_combined_data(data_dir: Path) -> pd.DataFrame:
    """Load all_repos_wave1.csv or assemble from per-repo CSVs."""
    combined_path = data_dir / "all_repos_wave1.csv"
    if combined_path.exists():
        print(f"  Loading combined data from {combined_path}")
        return pd.read_csv(combined_path)

    # Try assembling from per-repo files
    csvs = list(data_dir.glob("*_wave1.csv"))
    if not csvs:
        csvs = list((data_dir / "repos").glob("*/*_wave1.csv"))
    if not csvs:
        raise FileNotFoundError(f"No wave1 CSV files found in {data_dir}")

    dfs = []
    for csv_path in csvs:
        df = pd.read_csv(csv_path)
        if "repo" not in df.columns:
            df["repo"] = csv_path.stem.replace("_wave1", "")
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    print(f"  Assembled {len(combined)} commits from {len(csvs)} repo files")
    return combined


def load_event_validation() -> dict | None:
    """Load Step 3 results to get predictive metrics."""
    path = DATA_DIR / "event_validation_results.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def classify_repos(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into event repos and clean repos."""
    repos = df["repo"].unique()
    clean_repos = [r for r in repos if r not in EVENT_REPOS]
    event_repos = [r for r in repos if r in EVENT_REPOS]

    print(f"  Event repos ({len(event_repos)}): {sorted(event_repos)}")
    print(f"  Clean repos ({len(clean_repos)}): {len(clean_repos)} repos")

    return df[df["repo"].isin(clean_repos)].copy(), df[df["repo"].isin(event_repos)].copy()


# ═══════════════════════════════════════════════════════════════════
# ANALYSIS FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def cohens_d(pre: np.ndarray, post: np.ndarray) -> float:
    """Compute Cohen's d effect size."""
    if len(pre) < 2 or len(post) < 2:
        return 0.0
    pooled_std = np.sqrt(
        ((len(pre) - 1) * pre.std()**2 + (len(post) - 1) * post.std()**2)
        / max(len(pre) + len(post) - 2, 1)
    )
    return float((post.mean() - pre.mean()) / pooled_std) if pooled_std > 0 else 0.0


def classify_effect(d: float, metric: str) -> str:
    """Classify effect as improved/neutral/worsened.

    Direction depends on the metric:
    - test_ratio: higher is healthier
    - file_churn_gini: lower is healthier (more equal distribution)
    - total_churn / max_file_churn: lower is healthier (smaller changes)
    - cross_boundary: depends on context
    """
    # Metrics where increase = healthier
    higher_is_better = {"test_ratio", "add_delete_ratio"}
    # Metrics where decrease = healthier
    lower_is_better = {"total_churn", "max_file_churn", "file_churn_gini", "files_changed"}

    if abs(d) < SMALL_EFFECT:
        return "neutral"

    if metric in higher_is_better:
        return "improved" if d > 0 else "worsened"
    elif metric in lower_is_better:
        return "improved" if d < 0 else "worsened"
    else:
        # Ambiguous metrics: report magnitude only
        return "shifted"


def compute_ai_adoption_signal(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-repo AI adoption proxy.

    Co-authored-by trailers are unreliable (often omitted), so we use
    structural proxies instead:
    - Bot commit fraction (dependabot, renovate, etc.)
    - Post-2023 commit velocity change (repos with higher AI adoption
      tend to show increased commit frequency)
    - GitHub bot PR percentage (from github_metrics if available)
    """
    results = []

    for repo in df["repo"].unique():
        rdf = df[df["repo"] == repo]

        if "timestamp" not in rdf.columns:
            continue

        pre = rdf[rdf["timestamp"] < ERA_BOUNDARY_TS]
        post = rdf[rdf["timestamp"] >= ERA_BOUNDARY_TS]

        if len(post) == 0 or len(pre) == 0:
            continue

        # Bot commit fraction (post-2023)
        bot_fraction = 0.0
        if "author_email" in post.columns:
            bot_mask = post["author_email"].str.lower().apply(
                lambda x: any(p in str(x) for p in BOT_PATTERNS)
            )
            bot_fraction = bot_mask.mean()

        # Commit velocity ratio (post/pre, normalized by time span)
        pre_span = (pre["timestamp"].max() - pre["timestamp"].min()) / 86400  # days
        post_span = (post["timestamp"].max() - post["timestamp"].min()) / 86400
        pre_rate = len(pre) / max(pre_span, 1)
        post_rate = len(post) / max(post_span, 1)
        velocity_ratio = post_rate / pre_rate if pre_rate > 0 else 1.0

        # Load GitHub bot PR percentage if available
        gh_bot_pct = 0.0
        gh_path = DATA_DIR / "github_metrics" / f"{repo}_github.csv"
        if gh_path.exists():
            gh_df = pd.read_csv(gh_path)
            post_gh = gh_df[gh_df["quarter"] >= "2023"]
            if len(post_gh) > 0 and "bot_pr_pct" in post_gh.columns:
                gh_bot_pct = post_gh["bot_pr_pct"].mean()

        # Combined signal: bot fraction + velocity acceleration + GitHub bot PRs
        # Higher = more automation/AI adoption
        velocity_signal = max(0, velocity_ratio - 1.0)  # Only count acceleration
        total_signal = bot_fraction + 0.5 * velocity_signal + gh_bot_pct

        results.append({
            "repo": repo,
            "n_pre_2023": len(pre),
            "n_post_2023": len(post),
            "bot_fraction": round(float(bot_fraction), 4),
            "velocity_ratio": round(float(velocity_ratio), 4),
            "gh_bot_pr_pct": round(float(gh_bot_pct), 4),
            "total_ai_signal": round(float(total_signal), 4),
        })

    return pd.DataFrame(results)


def analyze_pre_post_effects(clean_df: pd.DataFrame,
                             features: list[str]) -> list[dict]:
    """Compute per-metric pre/post-2023 effect sizes across clean repos."""
    results = []

    for feat in features:
        if feat not in clean_df.columns:
            continue

        repo_effects = []
        for repo in clean_df["repo"].unique():
            rdf = clean_df[clean_df["repo"] == repo]

            if "timestamp" in rdf.columns:
                pre = rdf[rdf["timestamp"] < ERA_BOUNDARY_TS][feat].dropna().values
                post = rdf[rdf["timestamp"] >= ERA_BOUNDARY_TS][feat].dropna().values
            else:
                continue

            if len(pre) < 50 or len(post) < 50:
                continue

            d = cohens_d(pre, post)
            repo_effects.append(d)

        if not repo_effects:
            continue

        mean_d = float(np.mean(repo_effects))
        median_d = float(np.median(repo_effects))
        std_d = float(np.std(repo_effects))
        n_repos = len(repo_effects)

        classification = classify_effect(mean_d, feat)

        # Count repos by direction
        n_improved = sum(1 for d in repo_effects if classify_effect(d, feat) == "improved")
        n_worsened = sum(1 for d in repo_effects if classify_effect(d, feat) == "worsened")
        n_neutral = n_repos - n_improved - n_worsened

        results.append({
            "metric": feat,
            "mean_cohens_d": round(mean_d, 4),
            "median_cohens_d": round(median_d, 4),
            "std_cohens_d": round(std_d, 4),
            "n_repos": n_repos,
            "classification": classification,
            "n_improved": n_improved,
            "n_worsened": n_worsened,
            "n_neutral": n_neutral,
        })

    return results


def dose_response_analysis(clean_df: pd.DataFrame, ai_adoption: pd.DataFrame,
                           features: list[str]) -> list[dict]:
    """Test whether repos with higher AI adoption show different metric trajectories."""
    if len(ai_adoption) == 0:
        return []

    # Split repos by AI adoption (median split)
    median_signal = ai_adoption["total_ai_signal"].median()
    high_ai = set(ai_adoption[ai_adoption["total_ai_signal"] > median_signal]["repo"])
    low_ai = set(ai_adoption[ai_adoption["total_ai_signal"] <= median_signal]["repo"])

    results = []
    for feat in features:
        if feat not in clean_df.columns:
            continue

        high_effects = []
        low_effects = []

        for repo in clean_df["repo"].unique():
            rdf = clean_df[clean_df["repo"] == repo]
            if "timestamp" not in rdf.columns:
                continue

            pre = rdf[rdf["timestamp"] < ERA_BOUNDARY_TS][feat].dropna().values
            post = rdf[rdf["timestamp"] >= ERA_BOUNDARY_TS][feat].dropna().values

            if len(pre) < 50 or len(post) < 50:
                continue

            d = cohens_d(pre, post)
            if repo in high_ai:
                high_effects.append(d)
            elif repo in low_ai:
                low_effects.append(d)

        if len(high_effects) < 3 or len(low_effects) < 3:
            continue

        # Mann-Whitney U test: do high-AI repos differ from low-AI?
        u_stat, u_p = stats.mannwhitneyu(high_effects, low_effects, alternative="two-sided")

        results.append({
            "metric": feat,
            "high_ai_mean_d": round(float(np.mean(high_effects)), 4),
            "low_ai_mean_d": round(float(np.mean(low_effects)), 4),
            "difference": round(float(np.mean(high_effects) - np.mean(low_effects)), 4),
            "u_stat": float(u_stat),
            "u_p": float(u_p),
            "significant": u_p < 0.05,
            "n_high": len(high_effects),
            "n_low": len(low_effects),
        })

    return results


def identify_harness_gaps(effects: list[dict], validation_results: dict | None) -> list[dict]:
    """Identify metrics that predict problems but LLMs don't fix.

    Harness gap = metric is predictive (from Step 3) AND not improved by LLM adoption.
    """
    # Get predictive metrics from Step 3
    predictive_metrics = set()
    if validation_results and "metric_rankings" in validation_results:
        for m in validation_results["metric_rankings"]:
            if m.get("detection_rate", 0) > 0.3:
                predictive_metrics.add(m["metric"])

    gaps = []
    for effect in effects:
        metric = effect["metric"]
        is_predictive = metric in predictive_metrics
        is_unfixed = effect["classification"] in ("neutral", "worsened", "shifted")

        if is_predictive and is_unfixed:
            gaps.append({
                "metric": metric,
                "classification": effect["classification"],
                "mean_effect": effect["mean_cohens_d"],
                "n_repos": effect["n_repos"],
                "severity": "high" if effect["classification"] == "worsened" else "medium",
                "recommendation": _gap_recommendation(metric, effect),
            })

    gaps.sort(key=lambda x: 0 if x["severity"] == "high" else 1)
    return gaps


def _gap_recommendation(metric: str, effect: dict) -> str:
    """Generate recommendation for a harness gap."""
    recs = {
        "file_churn_gini": "Monitor churn concentration — LLMs generate code in few files, increasing hotspot risk",
        "max_file_churn": "Flag large single-file changes for architectural review",
        "total_churn": "Track commit size trends — LLMs may increase raw output without proportional quality",
        "cross_boundary": "Enforce cross-boundary review rules (src+test+config changes need multi-reviewer)",
        "test_ratio": "Require minimum test-to-code ratio in LLM-generated changes",
        "files_changed": "Alert on high file scatter — may indicate unfocused LLM-generated refactoring",
        "ext_count": "Monitor multi-language commits for integration risk",
        "add_delete_ratio": "Track code growth vs cleanup ratio",
    }
    return recs.get(metric, f"Monitor {metric} for structural degradation")


# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════

def plot_blind_spots(effects: list[dict], gaps: list[dict]):
    """Bar chart of effect sizes by metric, colored by LLM impact."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    if not effects:
        print("  No data for blind spots figure")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    metrics = [e["metric"] for e in effects]
    d_values = [e["mean_cohens_d"] for e in effects]
    classifications = [e["classification"] for e in effects]

    gap_metrics = {g["metric"] for g in gaps}

    colors = []
    for m, c in zip(metrics, classifications):
        if m in gap_metrics:
            colors.append("#d62728")  # Red: harness gap
        elif c == "improved":
            colors.append("#2ca02c")  # Green: improved
        elif c == "worsened":
            colors.append("#ff7f0e")  # Orange: worsened
        else:
            colors.append("#7f7f7f")  # Gray: neutral/shifted

    bars = ax.bar(range(len(metrics)), d_values, color=colors, edgecolor="black", linewidth=0.5)

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Cohen's d (pre → post-2023)")
    ax.set_title("LLM-Era Impact on Structural Metrics (Clean Repos)")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.axhline(y=SMALL_EFFECT, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.axhline(y=-SMALL_EFFECT, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2ca02c", label="LLM-improved"),
        Patch(facecolor="#7f7f7f", label="Neutral/shifted"),
        Patch(facecolor="#d62728", label="Harness gap (predictive + unfixed)"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_llm_blind_spots.pdf", dpi=300)
    fig.savefig(FIGURE_DIR / "fig_llm_blind_spots.png", dpi=150)
    plt.close(fig)
    print(f"  Figure saved to {FIGURE_DIR / 'fig_llm_blind_spots.pdf'}")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="LLM blind spots analysis")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Path to large_scale data directory")
    args = parser.parse_args()

    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        candidates = [
            DATA_DIR / "large_scale",
            DATA_DIR / "oss_repos",
        ]
        data_dir = next((d for d in candidates if d.exists()), DATA_DIR)

    print("Phase 1 Step 4: LLM Blind Spots Analysis")
    print(f"  Data directory: {data_dir}")
    print("=" * 60)

    # Load data
    combined = load_combined_data(data_dir)
    print(f"  Total: {len(combined)} commits from {combined['repo'].nunique()} repos")

    # Split repos
    clean_df, event_df = classify_repos(combined)
    print(f"  Clean: {len(clean_df)} commits, Event: {len(event_df)} commits")

    # Determine which metrics to focus on
    validation = load_event_validation()
    if validation:
        predictive = validation.get("summary", {}).get("top_leading_indicators", [])
        print(f"  Predictive metrics from Step 3: {predictive}")
        features = predictive + [f for f in WAVE1_FEATURES if f not in predictive]
    else:
        print("  WARNING: No Step 3 results found, using all Wave 1 features")
        features = WAVE1_FEATURES

    # Pre/post-2023 effects on clean repos
    print(f"\n{'='*60}")
    print("PRE/POST-2023 EFFECT SIZES (Clean Repos)")
    print(f"{'='*60}")

    effects = analyze_pre_post_effects(clean_df, features)

    print(f"\n{'Metric':20s} {'Mean d':>8s} {'Median d':>9s} {'Repos':>6s} {'Class':>12s} "
          f"{'Improved':>9s} {'Neutral':>8s} {'Worsened':>9s}")
    print("-" * 90)
    for e in effects:
        print(f"{e['metric']:20s} {e['mean_cohens_d']:>+8.3f} {e['median_cohens_d']:>+9.3f} "
              f"{e['n_repos']:>6d} {e['classification']:>12s} "
              f"{e['n_improved']:>9d} {e['n_neutral']:>8d} {e['n_worsened']:>9d}")

    # AI adoption signal
    print(f"\n{'='*60}")
    print("AI ADOPTION SIGNAL")
    print(f"{'='*60}")

    ai_adoption = compute_ai_adoption_signal(clean_df)
    if len(ai_adoption) > 0:
        print(f"  Repos with AI signal data: {len(ai_adoption)}")
        print(f"  Mean bot fraction: {ai_adoption['bot_fraction'].mean():.4f}")
        print(f"  Mean velocity ratio: {ai_adoption['velocity_ratio'].mean():.4f}")
        print(f"  Mean total AI signal: {ai_adoption['total_ai_signal'].mean():.4f}")

        # Dose-response
        dose_results = dose_response_analysis(clean_df, ai_adoption, features)
        if dose_results:
            print(f"\n  Dose-Response (high vs low AI adoption):")
            for dr in dose_results:
                sig = "*" if dr["significant"] else " "
                print(f"    {dr['metric']:20s} high={dr['high_ai_mean_d']:+.3f} "
                      f"low={dr['low_ai_mean_d']:+.3f} diff={dr['difference']:+.3f} "
                      f"p={dr['u_p']:.4f} {sig}")

    # Identify harness gaps
    print(f"\n{'='*60}")
    print("HARNESS GAPS")
    print(f"{'='*60}")

    gaps = identify_harness_gaps(effects, validation)

    if gaps:
        print(f"  Found {len(gaps)} structural smells LLMs don't address:\n")
        for g in gaps:
            print(f"  [{g['severity'].upper()}] {g['metric']}")
            print(f"    Effect: d={g['mean_effect']:+.3f} ({g['classification']})")
            print(f"    Recommendation: {g['recommendation']}")
            print()
    else:
        print("  No harness gaps identified (all predictive metrics may be improving)")

    # Save results
    output = {
        "effects": effects,
        "ai_adoption": ai_adoption.to_dict(orient="records") if len(ai_adoption) > 0 else [],
        "dose_response": dose_results if "dose_results" in dir() else [],
        "harness_gaps": gaps,
        "summary": {
            "n_clean_repos": clean_df["repo"].nunique(),
            "n_event_repos": event_df["repo"].nunique(),
            "n_metrics_improved": sum(1 for e in effects if e["classification"] == "improved"),
            "n_metrics_neutral": sum(1 for e in effects if e["classification"] in ("neutral", "shifted")),
            "n_metrics_worsened": sum(1 for e in effects if e["classification"] == "worsened"),
            "n_harness_gaps": len(gaps),
        },
    }

    output_path = DATA_DIR / "llm_blind_spots.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    # Generate figure
    plot_blind_spots(effects, gaps)

    # Final summary
    print(f"\n{'='*60}")
    print("CONCLUSION")
    print(f"{'='*60}")
    if gaps:
        print(f"  These {len(gaps)} structural smells predict quality crises but LLMs don't address them:")
        for g in gaps:
            print(f"    - {g['metric']} ({g['severity']})")
        print(f"\n  → These are candidates for a code quality support harness.")
    else:
        print("  All predictive structural metrics show improvement in the LLM era.")
        print("  Consider whether the improvement is sufficient or just noise.")


if __name__ == "__main__":
    main()
