# Diff-Clustering: Structural Analysis of Code Change Patterns

Automated classification of source code changes using structural diff metrics and spherical k-means clustering. Benchmarked on 59 open-source repositories (673K commits).

## Papers

- **Original**: [Automated Classification of Source Code Changes Based on Metrics Clustering](https://arxiv.org/abs/2602.14591) (arXiv:2602.14591)
- **Follow-up**: `paper/paper_followup.tex` — Large-scale OSS benchmark with Structural Maturity Index, Review Risk scoring, and Convergence Analysis

## Methodology

Eight per-commit metrics extracted from `git log --numstat`:
1. `total_churn` — total lines added + deleted
2. `files_changed` — number of files modified
3. `add_delete_ratio` — ratio of additions to deletions
4. `ext_count` — number of distinct file extensions
5. `max_file_churn` — maximum churn in any single file
6. `file_churn_gini` — Gini coefficient of per-file churn distribution
7. `test_ratio` — fraction of changed files that are test files
8. `cross_boundary_rate` — fraction of commits touching multiple top-level directories

Features are L1-normalized to the unit simplex and clustered using spherical k-means (cosine distance).

## Scoring Instruments

### Structural Maturity Index (SMI)
Composite score: `SMI = (test_rate + (1-gini) + single_file_rate + (1-cross_boundary)) / 4`

Benchmarked against 59 OSS repos. Median: 0.61. Range: 0.28–0.78.

### Review Risk Rate
Classifies commits into risk categories:
- **Concentrated-untested**: high Gini, low test ratio (hotspot without tests)
- **Scattered-untested**: high files, low test ratio (broad changes without tests)
- **Large-untested**: high churn, low test ratio (bulk changes without tests)

Median across 59 repos: 18.7%.

### Convergence Gap
Tracks cosine similarity to mature vs immature OSS reference centroids over time. Positive gap = closer to mature patterns.

### Wasserstein Volatility
Wasserstein-1 distance between consecutive quarterly cluster distributions. PELT change-point detection identifies structural transitions.

## Repository Structure

```
diff_clustering/     # Python module (extract, cluster, score)
paper/               # LaTeX papers and figures
  paper_original.*   # arXiv:2602.14591
  paper_followup.*   # OSS benchmark paper
data/                # Public OSS analysis data
  oss_repos/         # Per-repo CSV feature files
notebooks/           # Jupyter analysis notebooks
skill/               # Claude Code skill definition
```

## Quick Start

```bash
pip install -r requirements-clustering.txt

# Extract metrics from any git repo
python run_analysis.py --repo /path/to/repo --output data/my_repo.csv

# Run large-scale analysis on multiple repos
python run_large_scale.py --repos-dir data/oss_repos/ --output data/benchmark.csv

# Generate business case report
python run_repo_business_case.py --commits data/my_repo.csv --output report.pdf
```

## Author

**Evgenii Kniazev** — ITMO University

Original dissertation: "Automated Classification of Source Code Changes via k-Means Clustering of Diff Metrics" (2009, ITMO University, supervised by Prof. A.A. Shalyto, co-authored with D.G. Shopyrin)

## License

MIT
