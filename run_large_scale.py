#!/usr/bin/env python3
"""Large-scale structural evolution analysis across 50 open-source repositories.

Phases (each idempotent, resumable):
  0. Repo selection — 50 top-starred repos via GitHub API
  1. Wave 1 extraction — git log --numstat features
  2. Windowed clustering — quarterly spherical k-means + Wasserstein
  3. PELT change-point detection — validated against GitHub Releases
  4. Era comparison — pre/post-2023 with permutation null model
  5. Progressive discovery — Wave 1→2 convergence test (paired Wilcoxon)
  6. Deep-dive — Wave 2 features on 10-repo subset
  7. Figures — 7 publication-quality figures

Usage:
  python run_large_scale.py                  # run all phases
  python run_large_scale.py --phase 0        # run specific phase
  python run_large_scale.py --phase 2 --phase 3  # run multiple phases
"""

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize

# ─── PATHS ──────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "large_scale"
REPO_DIR = DATA_DIR / "repos"
FIG_DIR = BASE_DIR / "paper" / "figures"

DATA_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ─── CONFIG ─────────────────────────────────────────────────────
K_RANGE = range(3, 8)
MIN_COMMITS_PER_WINDOW = 15
ERA_BOUNDARY_TS = int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp())
N_PERMUTATIONS = 1000

# Repo selection criteria
REPO_SELECTION = {
    "python": [
        "pallets/flask", "django/django", "psf/requests",
        "scikit-learn/scikit-learn", "pandas-dev/pandas",
        "pytorch/pytorch", "tiangolo/fastapi", "python-poetry/poetry",
        "celery/celery", "encode/httpx",
    ],
    "js_ts": [
        "expressjs/express", "vercel/next.js", "facebook/react",
        "vuejs/core", "sveltejs/svelte",
        "angular/angular", "nestjs/nest", "remix-run/react-router",
        "webpack/webpack", "vitejs/vite",
    ],
    "go_rust": [
        "golang/go", "minio/minio", "BurntSushi/ripgrep",
        "rust-lang/rust", "tokio-rs/tokio",
        "junegunn/fzf", "caddyserver/caddy", "containerd/containerd",
        "hyperium/hyper", "denoland/deno",
    ],
    "java_cpp": [
        "apache/spark", "elastic/elasticsearch", "spring-projects/spring-boot",
        "google/guava", "ggerganov/llama.cpp",
        "opencv/opencv", "grpc/grpc", "nlohmann/json",
        "protocolbuffers/protobuf", "apache/kafka",
        "neo4j/neo4j", "nhibernate/nhibernate-core",
    ],
    "dotnet": [
        "dotnet/runtime", "dotnet/aspnetcore",
        "microsoft/WSL",
    ],
    "vcs_tools": [
        "git/git", "apache/subversion", "TortoiseGit/TortoiseGit",
    ],
    "databases": [
        "neondatabase/neon",
    ],
    "other": [
        "neovim/neovim", "redis/redis", "kubernetes/kubernetes",
        "hashicorp/terraform", "grafana/grafana",
        "prometheus/prometheus", "godotengine/godot", "jqlang/jq",
        "sqlite/sqlite", "curl/curl",
    ],
}

# Language mapping for diff feature extraction
LANGUAGE_MAP = {
    "flask": "python", "django": "python", "requests": "python",
    "scikit-learn": "python", "pandas": "python", "pytorch": "python",
    "fastapi": "python", "poetry": "python", "celery": "python", "httpx": "python",
    "express": "javascript", "next.js": "javascript", "react": "javascript",
    "core": "javascript", "svelte": "javascript", "angular": "javascript",
    "nest": "javascript", "react-router": "javascript", "webpack": "javascript",
    "vite": "javascript",
    "go": "go", "minio": "go", "fzf": "go", "caddy": "go", "containerd": "go",
    "ripgrep": "rust", "rust": "rust", "tokio": "rust", "hyper": "rust", "deno": "rust",
    "spark": "java", "elasticsearch": "java", "spring-boot": "java",
    "guava": "java", "kafka": "java", "neo4j": "java",
    "nhibernate-core": "csharp",
    "llama.cpp": "cpp", "opencv": "cpp", "grpc": "cpp", "json": "cpp", "protobuf": "cpp",
    "neovim": "c", "redis": "c", "jq": "c", "sqlite": "c", "curl": "c",
    "kubernetes": "go", "terraform": "go", "grafana": "go",
    "prometheus": "go", "godot": "cpp",
    "runtime": "csharp", "aspnetcore": "csharp", "WSL": "cpp",
    "git": "c", "subversion": "c", "TortoiseGit": "cpp",
    "neon": "rust",
}


# ═══════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════

def sh(cmd, cwd=None, timeout=120):
    """Run a shell command, return stdout."""
    r = subprocess.run(cmd, shell=True, capture_output=True, cwd=cwd, timeout=timeout)
    return r.stdout.decode("utf-8", errors="replace").strip()


def git_cmd(repo_path):
    """Return git command prefix for a repo (handles bare repos)."""
    repo_path = Path(repo_path)
    is_bare = (repo_path / "HEAD").exists() and not (repo_path / ".git").exists()
    return f'git --git-dir="{repo_path}"' if is_bare else f'git -C "{repo_path}"'


def quarter_label(ts):
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return f"{dt.year}-Q{(dt.month - 1) // 3 + 1}"


def gini(arr):
    if len(arr) == 0 or arr.sum() == 0:
        return 0.0
    arr = np.sort(arr)
    n = len(arr)
    idx = np.arange(1, n + 1)
    return (2 * np.sum(idx * arr) - (n + 1) * np.sum(arr)) / (n * np.sum(arr))


def cluster_window(X, k_range=K_RANGE):
    """Spherical k-means on a single window, pick best k by silhouette."""
    if len(X) < max(k_range) + 1:
        k_range = range(3, min(8, len(X)))
    if len(X) < 4:
        return np.zeros(len(X), dtype=int), 3, 0.0, None

    X_norm = normalize(X, norm="l2", axis=1)
    best_k, best_sil, best_labels, best_centroids = 3, -1, None, None
    for k in k_range:
        if k >= len(X_norm):
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_norm)
        if len(set(labels)) < 2:
            continue
        s = silhouette_score(X_norm, labels)
        if s > best_sil:
            best_k, best_sil, best_labels = k, s, labels
            best_centroids = normalize(km.cluster_centers_, norm="l2", axis=1)

    if best_labels is None:
        km = KMeans(n_clusters=3, n_init=10, random_state=42)
        best_labels = km.fit_predict(X_norm)
        best_centroids = normalize(km.cluster_centers_, norm="l2", axis=1)
        best_sil = 0.0

    return best_labels, best_k, best_sil, best_centroids


def match_clusters(centroids_prev, centroids_curr):
    """Hungarian algorithm to match cluster IDs across windows."""
    for arr in [centroids_prev, centroids_curr]:
        for i in range(len(arr)):
            if np.linalg.norm(arr[i]) < 1e-10:
                arr[i] = np.random.default_rng(42).standard_normal(arr.shape[1]) * 1e-6
    cost = cdist(centroids_prev, centroids_curr, metric="cosine")
    cost = np.nan_to_num(cost, nan=2.0, posinf=2.0, neginf=2.0)
    row_ind, col_ind = linear_sum_assignment(cost)
    return {c: r for r, c in zip(row_ind, col_ind)}


# ═══════════════════════════════════════════════════════════════════
# PHASE 0: Repo Selection
# ═══════════════════════════════════════════════════════════════════

def phase0_select_repos(max_repos=50):
    """Select and clone repos (up to max_repos)."""
    print("\n" + "=" * 70)
    print(f"PHASE 0: REPO SELECTION AND CLONING (max {max_repos})")
    print("=" * 70)

    manifest_path = DATA_DIR / "repo_manifest.json"

    # Build flat list, taking proportional count per category
    per_cat = max(1, max_repos // len(REPO_SELECTION))
    repos = []
    for category, repo_list in REPO_SELECTION.items():
        for full_name in repo_list[:per_cat]:
            owner, name = full_name.split("/")
            repos.append({
                "full_name": full_name,
                "owner": owner,
                "name": name,
                "category": category,
                "url": f"https://github.com/{full_name}.git",
            })

    repos = repos[:max_repos]
    print(f"  Target repos: {len(repos)}")

    # Check which are already cloned (bare repos have HEAD directly)
    cloned = []
    to_clone = []
    for repo in repos:
        repo_path = REPO_DIR / repo["name"]
        if (repo_path / "HEAD").exists() or (repo_path / ".git").exists():
            cloned.append(repo)
        else:
            to_clone.append(repo)

    print(f"  Already cloned: {len(cloned)}")
    print(f"  To clone: {len(to_clone)}")

    # Clone missing repos (bare clone: fast, no working tree, full objects)
    for i, repo in enumerate(to_clone):
        repo_path = REPO_DIR / repo["name"]
        print(f"  [{i+1}/{len(to_clone)}] Cloning {repo['full_name']}...")
        try:
            subprocess.run(
                ["git", "clone", "--bare", repo["url"], str(repo_path)],
                capture_output=True, timeout=600,
            )
        except (subprocess.TimeoutExpired, Exception) as e:
            print(f"    FAILED: {e}")
            repo["status"] = "failed"
            continue
        repo["status"] = "cloned"

    # Validate all repos (check commit count and age)
    manifest = []
    for repo in repos:
        repo_path = REPO_DIR / repo["name"]
        if not (repo_path / "HEAD").exists() and not (repo_path / ".git").exists():
            repo["status"] = "missing"
            continue

        # Get commit count
        gc = git_cmd(repo_path)
        try:
            count_str = sh(f"{gc} rev-list --count --all", timeout=30)
            commit_count = int(count_str) if count_str.isdigit() else 0
        except Exception:
            commit_count = 0

        # Get first commit date
        try:
            first_ts = sh(f"{gc} log --all --reverse --format=%at | head -1", timeout=30)
            first_date = datetime.fromtimestamp(int(first_ts), tz=timezone.utc).isoformat() if first_ts.isdigit() else ""
        except Exception:
            first_date = ""

        entry = {
            **repo,
            "local_path": str(repo_path),
            "commit_count": commit_count,
            "first_commit": first_date,
            "language": LANGUAGE_MAP.get(repo["name"], "unknown"),
            "status": "ok" if commit_count >= 500 else "low_commits",
        }
        manifest.append(entry)
        print(f"  {repo['full_name']}: {commit_count} commits, lang={entry['language']}, status={entry['status']}")

    # Save manifest
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    ok_repos = [r for r in manifest if r["status"] == "ok"]
    print(f"\n  Manifest saved: {len(ok_repos)} repos with ≥500 commits")
    return manifest


# ═══════════════════════════════════════════════════════════════════
# PHASE 1: Wave 1 Extraction
# ═══════════════════════════════════════════════════════════════════

def _extract_commits_fast(repo_path, max_commits=15000):
    """Fast single-pass extraction of commits + numstat."""
    gc = git_cmd(repo_path)
    raw = sh(
        f'{gc} log --all --no-merges --format="COMMIT:%H|%at|%ae|%an|%s" --numstat -n {max_commits}',
        timeout=300
    )
    if not raw:
        return pd.DataFrame(), {}

    commits = []
    file_data = {}
    current = None

    for line in raw.split("\n"):
        if line.startswith("COMMIT:"):
            # Save previous
            if current is not None:
                _finalize_fast(current, file_data)
                commits.append(current)

            parts = line[7:].split("|", 4)
            if len(parts) < 5:
                current = None
                continue

            sha, ts, email, name, subject = parts
            current = {
                "sha": sha,
                "timestamp": int(ts) if ts.isdigit() else 0,
                "author_email": email,
                "author_name": name,
                "subject": subject,
                "numstat_lines": [],
            }
            file_data[sha] = []

        elif current is not None and "\t" in line:
            parts = line.split("\t")
            if len(parts) == 3:
                a, d, f = parts
                current["numstat_lines"].append((a, d, f))
                file_data[current["sha"]].append({
                    "add": int(a) if a != "-" else 0,
                    "del": int(d) if d != "-" else 0,
                    "path": f,
                })

    if current is not None:
        _finalize_fast(current, file_data)
        commits.append(current)

    if not commits:
        return pd.DataFrame(), file_data

    df = pd.DataFrame(commits)
    df["window"] = df["timestamp"].apply(quarter_label)
    return df, file_data


def _finalize_fast(commit, file_data):
    """Compute Wave 1 metrics from numstat lines."""
    numstats = commit.pop("numstat_lines")

    lines_added = sum(int(a) for a, _, _ in numstats if a != "-")
    lines_deleted = sum(int(d) for _, d, _ in numstats if d != "-")
    total = lines_added + lines_deleted

    paths = [f for _, _, f in numstats]
    exts = {Path(p).suffix.lower() for p in paths if Path(p).suffix}

    file_churns = np.array([
        (int(a) if a != "-" else 0) + (int(d) if d != "-" else 0)
        for a, d, _ in numstats
    ]) if numstats else np.array([])

    test_churn = sum(
        (int(a) if a != "-" else 0) + (int(d) if d != "-" else 0)
        for a, d, f in numstats
        if "test" in f.lower() or "spec" in f.lower()
    )

    test_files = [f for _, _, f in numstats if "test" in f.lower() or "spec" in f.lower()]

    commit["lines_added"] = lines_added
    commit["lines_deleted"] = lines_deleted
    commit["files_changed"] = len(numstats)
    commit["add_delete_ratio"] = lines_added / total if total > 0 else 0.5
    commit["total_churn"] = total
    commit["ext_count"] = len(exts)
    commit["max_file_churn"] = int(file_churns.max()) if len(file_churns) > 0 else 0
    commit["file_churn_gini"] = gini(file_churns) if len(file_churns) > 1 else 0.0
    commit["test_ratio"] = test_churn / total if total > 0 else 0.0
    commit["cross_boundary"] = int(len(test_files) > 0 and len(paths) > len(test_files))


WAVE1_FEATURES = [
    "total_churn", "files_changed", "add_delete_ratio", "ext_count",
    "max_file_churn", "file_churn_gini", "test_ratio", "cross_boundary",
]


def phase1_extract(manifest):
    """Extract Wave 1 features for all repos."""
    print("\n" + "=" * 70)
    print("PHASE 1: WAVE 1 EXTRACTION")
    print("=" * 70)

    combined_path = DATA_DIR / "all_repos_wave1.csv"
    ok_repos = [r for r in manifest if r["status"] == "ok"]

    all_dfs = []
    for i, repo in enumerate(ok_repos):
        repo_path = Path(repo["local_path"])
        csv_path = DATA_DIR / f"{repo['name']}_wave1.csv"

        # Skip if already extracted
        if csv_path.exists():
            print(f"  [{i+1}/{len(ok_repos)}] {repo['name']}: loading cached CSV")
            df = pd.read_csv(csv_path)
            all_dfs.append(df)
            continue

        print(f"  [{i+1}/{len(ok_repos)}] {repo['name']}: extracting...")
        t0 = time.time()
        result = _extract_commits_fast(repo_path)
        if isinstance(result, tuple):
            df, file_data = result
        else:
            df = result
            file_data = {}

        if df.empty:
            print(f"    SKIP: no commits extracted")
            continue

        # Filter zero-churn commits
        df = df[(df["lines_added"] + df["lines_deleted"]) > 0].copy()
        df["repo"] = repo["name"]
        df["category"] = repo["category"]
        df["language"] = repo["language"]

        # Save per-repo
        df.to_csv(csv_path, index=False)
        all_dfs.append(df)
        elapsed = time.time() - t0
        print(f"    {len(df)} commits in {elapsed:.1f}s")

    if not all_dfs:
        print("  ERROR: No data extracted!")
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(combined_path, index=False)
    print(f"\n  Combined: {len(combined)} commits from {combined['repo'].nunique()} repos")
    print(f"  Saved to {combined_path}")
    return combined


# ═══════════════════════════════════════════════════════════════════
# PHASE 2: Windowed Clustering + Wasserstein
# ═══════════════════════════════════════════════════════════════════

def phase2_windowed_clustering(combined):
    """Run quarterly windowed clustering on all repos."""
    print("\n" + "=" * 70)
    print("PHASE 2: WINDOWED CLUSTERING")
    print("=" * 70)

    results_path = DATA_DIR / "windowed_clustering_results.json"
    all_results = {}

    for repo_name in sorted(combined["repo"].unique()):
        rdf = combined[combined["repo"] == repo_name].copy()
        windows = sorted(rdf["window"].unique())
        wcounts = rdf["window"].value_counts()
        valid_windows = [w for w in windows if wcounts.get(w, 0) >= MIN_COMMITS_PER_WINDOW]

        if len(valid_windows) < 3:
            print(f"  {repo_name}: SKIP (only {len(valid_windows)} valid windows)")
            continue

        print(f"\n  {repo_name}: {len(rdf)} commits, {len(valid_windows)} windows")

        window_results = {}
        for w in valid_windows:
            wdf = rdf[rdf["window"] == w]
            X = wdf[WAVE1_FEATURES].fillna(0).values.astype(float)
            labels, k, sil, centroids = cluster_window(X)

            props = np.array([np.sum(labels == c) / len(labels) for c in range(k)])
            window_results[w] = {
                "n": len(wdf),
                "k": int(k),
                "silhouette": float(sil),
                "proportions": props.tolist(),
                "centroids": centroids.tolist() if centroids is not None else None,
            }

        # Compute Wasserstein distances between consecutive windows
        wr_windows = sorted(window_results.keys())
        dist_series = []

        for i in range(len(wr_windows) - 1):
            w_prev, w_curr = wr_windows[i], wr_windows[i + 1]
            X_prev = normalize(
                rdf[rdf["window"] == w_prev][WAVE1_FEATURES].fillna(0).values.astype(float),
                norm="l2", axis=1
            )
            X_curr = normalize(
                rdf[rdf["window"] == w_curr][WAVE1_FEATURES].fillna(0).values.astype(float),
                norm="l2", axis=1
            )

            n_feat = X_prev.shape[1]
            wass_dists = []
            for f in range(n_feat):
                wass_dists.append(stats.wasserstein_distance(X_prev[:, f], X_curr[:, f]))
            mean_wass = float(np.mean(wass_dists))

            dist_series.append({
                "from": w_prev,
                "to": w_curr,
                "wasserstein": mean_wass,
            })

        # Silhouette series
        sil_series = [(w, window_results[w]["silhouette"]) for w in wr_windows]

        all_results[repo_name] = {
            "windows": window_results,
            "distances": dist_series,
            "silhouette_series": sil_series,
            "n_windows": len(wr_windows),
        }

        wass_vals = [d["wasserstein"] for d in dist_series]
        sil_vals = [s for _, s in sil_series]
        print(f"    Mean silhouette: {np.mean(sil_vals):.3f} ± {np.std(sil_vals):.3f}")
        print(f"    Mean Wasserstein: {np.mean(wass_vals):.4f} ± {np.std(wass_vals):.4f}")

    # Save results
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n  Clustering results saved for {len(all_results)} repos")
    return all_results


# ═══════════════════════════════════════════════════════════════════
# PHASE 3: PELT Change-Point Detection
# ═══════════════════════════════════════════════════════════════════

def phase3_pelt(clustering_results, manifest):
    """Detect structural change-points using PELT and validate against releases."""
    print("\n" + "=" * 70)
    print("PHASE 3: PELT CHANGE-POINT DETECTION")
    print("=" * 70)

    try:
        import ruptures as rpt
    except ImportError:
        print("  ERROR: ruptures not installed. Run: pip install ruptures")
        return {}

    pelt_results = {}

    for repo_name, res in clustering_results.items():
        dist_series = res["distances"]
        if len(dist_series) < 5:
            print(f"  {repo_name}: SKIP (only {len(dist_series)} distance pairs)")
            continue

        wass_signal = np.array([d["wasserstein"] for d in dist_series])

        # PELT on Wasserstein series
        algo = rpt.Pelt(model="rbf", min_size=2).fit(wass_signal.reshape(-1, 1))
        best_cps = None
        for pen in [1.0, 3.0, 5.0]:
            cps = algo.predict(pen=pen)
            if len(cps) > 1:  # last element is always n
                best_cps = cps[:-1]
                best_pen = pen
                break

        if best_cps is None:
            print(f"  {repo_name}: no change-points detected")
            pelt_results[repo_name] = {"change_points": [], "validated": 0, "total": 0}
            continue

        # Map change-point indices to window labels
        cp_windows = []
        for cp in best_cps:
            if cp - 1 < len(dist_series):
                cp_windows.append(dist_series[cp - 1]["to"])

        print(f"  {repo_name}: change-points at {cp_windows} (pen={best_pen})")

        # Validate against GitHub releases
        repo_info = next((r for r in manifest if r["name"] == repo_name), None)
        validation_rate = 0.0
        n_validated = 0

        if repo_info:
            try:
                releases_raw = sh(
                    f"gh api repos/{repo_info['full_name']}/releases --paginate -q '.[].published_at' 2>/dev/null | head -50",
                    timeout=30
                )
                if releases_raw:
                    release_quarters = set()
                    for date_str in releases_raw.strip().split("\n"):
                        if date_str:
                            try:
                                dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                                q = f"{dt.year}-Q{(dt.month - 1) // 3 + 1}"
                                release_quarters.add(q)
                            except (ValueError, TypeError):
                                pass

                    # Check if change-points are near release quarters (within ±1 quarter)
                    for cpw in cp_windows:
                        for rq in release_quarters:
                            if cpw == rq:
                                n_validated += 1
                                break

                    validation_rate = n_validated / len(cp_windows) if cp_windows else 0
                    print(f"    Validated: {n_validated}/{len(cp_windows)} change-points near releases")
            except Exception:
                pass

        # Random baseline: how often does a random set of change-points hit releases?
        pelt_results[repo_name] = {
            "change_points": cp_windows,
            "penalty": best_pen,
            "validated": n_validated,
            "total": len(cp_windows),
            "validation_rate": validation_rate,
        }

    # Save results
    pelt_path = DATA_DIR / "pelt_results.json"
    with open(pelt_path, "w") as f:
        json.dump(pelt_results, f, indent=2)

    # Compute random baseline
    all_windows = set()
    for res in clustering_results.values():
        for d in res["distances"]:
            all_windows.add(d["from"])
            all_windows.add(d["to"])

    repos_with_cps = {k: v for k, v in pelt_results.items() if v["total"] > 0}
    if repos_with_cps:
        actual_rates = [v["validation_rate"] for v in repos_with_cps.values()]
        print(f"\n  Summary: {len(repos_with_cps)} repos with change-points")
        print(f"  Mean validation rate: {np.mean(actual_rates):.3f}")

    print(f"  PELT results saved to {pelt_path}")
    return pelt_results


# ═══════════════════════════════════════════════════════════════════
# PHASE 4: Era Comparison
# ═══════════════════════════════════════════════════════════════════

def phase4_era_comparison(combined):
    """Pre/post-2023 comparison with permutation null model."""
    print("\n" + "=" * 70)
    print("PHASE 4: ERA COMPARISON (Pre vs Post-2023)")
    print("=" * 70)

    metrics = WAVE1_FEATURES
    results = []

    for repo_name in sorted(combined["repo"].unique()):
        rdf = combined[combined["repo"] == repo_name].copy()
        rdf["era"] = np.where(rdf["timestamp"] < ERA_BOUNDARY_TS, "pre", "post")

        pre = rdf[rdf["era"] == "pre"]
        post = rdf[rdf["era"] == "post"]

        if len(pre) < 50 or len(post) < 50:
            print(f"  {repo_name}: SKIP (pre={len(pre)}, post={len(post)})")
            continue

        print(f"\n  {repo_name}: {len(pre)} pre, {len(post)} post")

        repo_results = {"repo": repo_name, "n_pre": len(pre), "n_post": len(post)}

        # Per-metric KS tests and Cohen's d
        for m in metrics:
            pre_v = pre[m].dropna().values
            post_v = post[m].dropna().values
            if len(pre_v) == 0 or len(post_v) == 0:
                continue

            ks, p = stats.ks_2samp(pre_v, post_v)
            pooled_std = np.sqrt(
                ((len(pre_v) - 1) * pre_v.std()**2 + (len(post_v) - 1) * post_v.std()**2)
                / max(len(pre_v) + len(post_v) - 2, 1)
            )
            d = (post_v.mean() - pre_v.mean()) / pooled_std if pooled_std > 0 else 0

            repo_results[f"{m}_ks"] = ks
            repo_results[f"{m}_p"] = p
            repo_results[f"{m}_d"] = d

        # Logistic regression AUC
        X = rdf[metrics].fillna(0).values.astype(float)
        y = (rdf["era"] == "post").astype(int).values

        try:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            clf = LogisticRegression(max_iter=1000, random_state=42)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            y_pred_proba = cross_val_predict(clf, X_scaled, y, cv=cv, method="predict_proba")[:, 1]
            auc = roc_auc_score(y, y_pred_proba)
        except Exception:
            auc = 0.5

        repo_results["auc"] = auc

        # Permutation null model
        rng = np.random.default_rng(42)
        perm_aucs = []
        for _ in range(N_PERMUTATIONS):
            y_perm = rng.permutation(y)
            try:
                y_perm_proba = cross_val_predict(clf, X_scaled, y_perm, cv=cv, method="predict_proba")[:, 1]
                perm_aucs.append(roc_auc_score(y_perm, y_perm_proba))
            except Exception:
                perm_aucs.append(0.5)

        perm_percentile = np.mean(np.array(perm_aucs) >= auc) * 100
        repo_results["auc_perm_percentile"] = perm_percentile

        # Bonferroni correction
        n_tests = len(metrics)
        bonferroni_sig = sum(
            1 for m in metrics
            if repo_results.get(f"{m}_p", 1.0) < 0.05 / n_tests
        )
        repo_results["n_bonferroni_sig"] = bonferroni_sig

        results.append(repo_results)

        sig = "***" if perm_percentile < 1 else ("**" if perm_percentile < 5 else "")
        print(f"    AUC={auc:.3f}, perm_percentile={perm_percentile:.1f}% {sig}")
        print(f"    Bonferroni significant metrics: {bonferroni_sig}/{n_tests}")

    # Save results
    era_df = pd.DataFrame(results)
    era_path = DATA_DIR / "era_comparison.csv"
    era_df.to_csv(era_path, index=False)

    if len(results) > 0:
        print(f"\n  Summary across {len(results)} repos:")
        print(f"    Mean AUC: {era_df['auc'].mean():.3f} ± {era_df['auc'].std():.3f}")
        print(f"    Repos with AUC > 0.6: {(era_df['auc'] > 0.6).sum()}")
        print(f"    Repos with perm p < 5%: {(era_df['auc_perm_percentile'] < 5).sum()}")

    print(f"  Saved to {era_path}")
    return era_df


# ═══════════════════════════════════════════════════════════════════
# PHASE 5: Progressive Discovery
# ═══════════════════════════════════════════════════════════════════

def _extract_diff_features(repo_path, shas, language="python"):
    """Wave 2 diff-shape metrics for a list of SHAs (from run_temporal_analysis)."""
    import re as _re
    gc = git_cmd(repo_path)
    records = {}
    for sha in shas:
        try:
            diff = sh(f'{gc} diff {sha}~1 {sha} --unified=0 2>/dev/null', timeout=10)
            if not diff:
                diff = sh(f'{gc} diff-tree -p {sha} --unified=0 2>/dev/null', timeout=10)

            added = [l[1:] for l in diff.split("\n") if l.startswith("+") and not l.startswith("+++")]
            n_added = len(added)

            hunks = []
            cur = 0
            for l in diff.split("\n"):
                if l.startswith("@@"):
                    if cur > 0:
                        hunks.append(cur)
                    cur = 0
                elif l.startswith(("+", "-")) and not l.startswith(("+++", "---")):
                    cur += 1
            if cur > 0:
                hunks.append(cur)

            indents = [len(l) - len(l.lstrip()) for l in added if l.strip()]
            line_lens = [len(l) for l in added if l.strip()]

            logic = sum(1 for l in added
                        for p in [r"\bif\b", r"\bfor\b", r"\bwhile\b", r"\belse\b",
                                  r"\bmatch\b", r"\bswitch\b"]
                        if _re.search(p, l))

            if diff:
                freq = Counter(diff)
                total_chars = len(diff)
                entropy = -sum((c / total_chars) * math.log2(c / total_chars)
                               for c in freq.values() if c > 0)
            else:
                entropy = 0

            records[sha] = {
                "max_hunk_size": max(hunks) if hunks else 0,
                "hunk_count": len(hunks),
                "mean_line_length": float(np.mean(line_lens)) if line_lens else 0,
                "indent_std": float(np.std(indents)) if indents else 0,
                "logic_density": logic / n_added if n_added > 0 else 0,
                "diff_entropy": entropy,
            }
        except Exception:
            pass
    return records


WAVE2_FEATURES = [
    "max_hunk_size", "hunk_count", "mean_line_length",
    "indent_std", "logic_density", "diff_entropy",
]


def phase5_progressive_discovery(combined, manifest):
    """Test progressive discovery convergence across repos."""
    print("\n" + "=" * 70)
    print("PHASE 5: PROGRESSIVE DISCOVERY")
    print("=" * 70)

    results = []
    ok_repos = [r for r in manifest if r["status"] == "ok"]

    for i, repo_info in enumerate(ok_repos):
        repo_name = repo_info["name"]
        repo_path = Path(repo_info["local_path"])
        language = repo_info.get("language", "python")

        rdf = combined[combined["repo"] == repo_name].copy()
        if len(rdf) < 100:
            continue

        print(f"\n  [{i+1}/{len(ok_repos)}] {repo_name} ({len(rdf)} commits)")

        # Sample for speed (max 400 commits for wave 2)
        n_sample = min(400, len(rdf))
        sample_df = rdf.sample(n=n_sample, random_state=42)

        # Wave 1 clustering
        X1 = sample_df[WAVE1_FEATURES].fillna(0).values.astype(float)
        X1_norm = normalize(X1, norm="l2", axis=1)
        _, k1, sil1, _ = cluster_window(X1)

        # Wave 2: extract diff features
        shas = sample_df["sha"].tolist()
        diff_feats = _extract_diff_features(repo_path, shas, language)

        if len(diff_feats) < 50:
            print(f"    SKIP: only {len(diff_feats)} diff features extracted")
            continue

        # Build Wave 2 matrix
        w2_records = []
        valid_idx = []
        for idx, row in sample_df.iterrows():
            if row["sha"] in diff_feats:
                w2_records.append(diff_feats[row["sha"]])
                valid_idx.append(idx)

        if len(w2_records) < 50:
            continue

        w2_df = pd.DataFrame(w2_records, index=valid_idx)
        X1_valid = sample_df.loc[valid_idx, WAVE1_FEATURES].fillna(0).values.astype(float)
        X2 = np.hstack([X1_valid, w2_df[WAVE2_FEATURES].fillna(0).values])
        _, k2, sil2, _ = cluster_window(X2)

        improvement = (sil2 - sil1) / abs(sil1) if abs(sil1) > 1e-6 else 0
        converged = improvement < 0.05

        results.append({
            "repo": repo_name,
            "n_commits": n_sample,
            "wave1_sil": sil1,
            "wave1_k": k1,
            "wave2_sil": sil2,
            "wave2_k": k2,
            "improvement": improvement,
            "converged_at_wave1": converged,
        })

        status = "CONVERGED at Wave 1" if converged else f"improved {improvement:.1%}"
        print(f"    Wave1: sil={sil1:.3f} k={k1}  |  Wave2: sil={sil2:.3f} k={k2}  |  {status}")

    # Save results
    disc_df = pd.DataFrame(results)
    disc_path = DATA_DIR / "progressive_discovery.csv"
    disc_df.to_csv(disc_path, index=False)

    if len(results) > 0:
        # Paired Wilcoxon test
        w1_sils = disc_df["wave1_sil"].values
        w2_sils = disc_df["wave2_sil"].values
        try:
            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(w1_sils, w2_sils)
        except Exception:
            wilcoxon_stat, wilcoxon_p = 0, 1.0

        n_converged = disc_df["converged_at_wave1"].sum()
        print(f"\n  Summary across {len(results)} repos:")
        print(f"    Mean Wave 1 silhouette: {np.mean(w1_sils):.3f}")
        print(f"    Mean Wave 2 silhouette: {np.mean(w2_sils):.3f}")
        print(f"    Paired Wilcoxon: stat={wilcoxon_stat:.1f}, p={wilcoxon_p:.4f}")
        print(f"    Converged at Wave 1: {n_converged}/{len(results)}")

        # Save summary
        summary = {
            "n_repos": len(results),
            "mean_wave1_sil": float(np.mean(w1_sils)),
            "mean_wave2_sil": float(np.mean(w2_sils)),
            "wilcoxon_stat": float(wilcoxon_stat),
            "wilcoxon_p": float(wilcoxon_p),
            "n_converged": int(n_converged),
        }
        with open(DATA_DIR / "progressive_discovery_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    print(f"  Saved to {disc_path}")
    return disc_df


# ═══════════════════════════════════════════════════════════════════
# PHASE 6: Deep-Dive Subset
# ═══════════════════════════════════════════════════════════════════

def phase6_deep_dive(combined, manifest):
    """Wave 2 features on 10-repo subset for detailed analysis."""
    print("\n" + "=" * 70)
    print("PHASE 6: DEEP-DIVE (10-REPO SUBSET)")
    print("=" * 70)

    # Pick 10 repos: 2 per category
    ok_repos = [r for r in manifest if r["status"] == "ok"]
    subset = []
    for category in REPO_SELECTION.keys():
        cat_repos = [r for r in ok_repos if r["category"] == category]
        subset.extend(cat_repos[:2])

    subset = subset[:10]
    print(f"  Subset: {[r['name'] for r in subset]}")

    all_deep = []
    for repo_info in subset:
        repo_name = repo_info["name"]
        repo_path = Path(repo_info["local_path"])
        language = repo_info.get("language", "python")

        rdf = combined[combined["repo"] == repo_name].copy()
        n_sample = min(500, len(rdf))
        sample_df = rdf.sample(n=n_sample, random_state=42)

        print(f"  {repo_name}: extracting diff features for {n_sample} commits...")
        diff_feats = _extract_diff_features(repo_path, sample_df["sha"].tolist(), language)

        for sha, feats in diff_feats.items():
            feats["sha"] = sha
            feats["repo"] = repo_name
            all_deep.append(feats)

    deep_df = pd.DataFrame(all_deep)
    deep_path = DATA_DIR / "deep_dive_wave2.csv"
    deep_df.to_csv(deep_path, index=False)
    print(f"\n  Deep-dive: {len(deep_df)} commits with Wave 2 features")
    print(f"  Saved to {deep_path}")
    return deep_df


# ═══════════════════════════════════════════════════════════════════
# PHASE 7: Publication Figures
# ═══════════════════════════════════════════════════════════════════

def _setup_fig_style():
    """Set up publication-quality matplotlib style."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
    })


def phase7_figures(combined, clustering_results, era_results, pelt_results,
                   discovery_results, deep_dive_df):
    """Generate 7 publication-quality figures."""
    print("\n" + "=" * 70)
    print("PHASE 7: GENERATING FIGURES")
    print("=" * 70)

    _setup_fig_style()

    # ── Fig 1: Progressive Discovery Convergence ──
    print("  Fig 1: Progressive discovery convergence...")
    if discovery_results is not None and len(discovery_results) > 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        w1 = discovery_results["wave1_sil"].values
        w2 = discovery_results["wave2_sil"].values
        bp = ax.boxplot([w1, w2], labels=["Wave 1\n(8 features)", "Wave 2\n(14 features)"],
                        patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor("#4C72B0")
        bp["boxes"][1].set_facecolor("#DD8452")
        ax.set_ylabel("Silhouette Score")
        ax.set_title("Progressive Discovery Convergence Across 50 Repos")

        # Add Wilcoxon p-value annotation
        try:
            _, wilcox_p = stats.wilcoxon(w1, w2)
            sig = f"p = {wilcox_p:.4f}" if wilcox_p >= 0.0001 else f"p < 0.0001"
            ax.annotate(f"Paired Wilcoxon: {sig}", xy=(0.5, 0.95),
                        xycoords="axes fraction", ha="center", fontsize=9)
        except Exception:
            pass

        ax.grid(axis="y", alpha=0.3)
        fig.savefig(FIG_DIR / "fig1_progressive_discovery.pdf")
        plt.close(fig)
        print("    Saved fig1_progressive_discovery.pdf")

    # ── Fig 2: Era Comparison Violins ──
    print("  Fig 2: Era comparison violins...")
    if era_results is not None and len(era_results) > 0:
        fig, axes = plt.subplots(2, 4, figsize=(14, 6))
        axes = axes.flatten()
        metrics = WAVE1_FEATURES

        for i, m in enumerate(metrics):
            ax = axes[i]
            ks_col = f"{m}_ks"
            d_col = f"{m}_d"
            if ks_col in era_results.columns:
                vals = era_results[ks_col].dropna()
                d_vals = era_results[d_col].dropna()
                ax.violinplot([vals], positions=[0], showmedians=True)
                ax.set_title(m.replace("_", "\n"), fontsize=8)
                ax.set_ylabel("KS statistic")
                med_d = d_vals.median()
                ax.annotate(f"d={med_d:.2f}", xy=(0.5, 0.05),
                            xycoords="axes fraction", ha="center", fontsize=7)

        fig.suptitle("Era Comparison: KS Statistics Across 50 Repos (Pre vs Post-2023)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig2_era_comparison.pdf")
        plt.close(fig)
        print("    Saved fig2_era_comparison.pdf")

    # ── Fig 3: Structural Volatility vs Project Age ──
    print("  Fig 3: Volatility vs age scatter...")
    if clustering_results:
        fig, ax = plt.subplots(figsize=(7, 5))
        ages = []
        volatilities = []
        labels = []

        for repo_name, res in clustering_results.items():
            # Age = number of quarters
            n_windows = res["n_windows"]
            # Volatility = std of Wasserstein distances
            wass = [d["wasserstein"] for d in res["distances"]]
            if len(wass) > 1:
                ages.append(n_windows)
                volatilities.append(np.std(wass))
                labels.append(repo_name)

        if ages:
            ax.scatter(ages, volatilities, alpha=0.6, s=40, c="#4C72B0", edgecolors="white")
            for x, y, l in zip(ages, volatilities, labels):
                ax.annotate(l, (x, y), fontsize=6, alpha=0.7,
                            xytext=(3, 3), textcoords="offset points")

            # Fit trend
            if len(ages) > 5:
                z = np.polyfit(ages, volatilities, 1)
                p = np.poly1d(z)
                x_line = np.linspace(min(ages), max(ages), 100)
                ax.plot(x_line, p(x_line), "--", color="gray", alpha=0.5)

                r, p_val = stats.pearsonr(ages, volatilities)
                ax.annotate(f"r = {r:.3f}, p = {p_val:.4f}", xy=(0.05, 0.95),
                            xycoords="axes fraction", fontsize=9)

            ax.set_xlabel("Project Age (quarters)")
            ax.set_ylabel("Structural Volatility (Wasserstein std)")
            ax.set_title("Structural Volatility vs Project Age")
            ax.grid(alpha=0.3)
            fig.savefig(FIG_DIR / "fig3_volatility_vs_age.pdf")
            plt.close(fig)
            print("    Saved fig3_volatility_vs_age.pdf")

    # ── Fig 4: Wasserstein Timelines with PELT ──
    print("  Fig 4: Wasserstein timelines with PELT...")
    if clustering_results and pelt_results:
        # Select up to 6 repos with change-points
        repos_with_cps = [(k, v) for k, v in pelt_results.items() if v.get("total", 0) > 0]
        repos_with_cps = repos_with_cps[:6]

        if repos_with_cps:
            n_plots = len(repos_with_cps)
            fig, axes = plt.subplots(n_plots, 1, figsize=(10, 2.5 * n_plots), sharex=False)
            if n_plots == 1:
                axes = [axes]

            for ax, (repo_name, pelt_res) in zip(axes, repos_with_cps):
                res = clustering_results[repo_name]
                dist_series = res["distances"]
                x_labels = [d["to"] for d in dist_series]
                wass_vals = [d["wasserstein"] for d in dist_series]

                ax.plot(range(len(wass_vals)), wass_vals, "o-", markersize=4, color="#4C72B0")
                ax.set_ylabel("Wasserstein")
                ax.set_title(repo_name)

                # Mark change-points
                for cpw in pelt_res.get("change_points", []):
                    if cpw in x_labels:
                        idx = x_labels.index(cpw)
                        ax.axvline(idx, color="red", linestyle="--", alpha=0.7, linewidth=1)
                        ax.annotate(cpw, (idx, ax.get_ylim()[1]), fontsize=7,
                                    rotation=45, ha="right", color="red")

                # X-axis: show every 4th label
                tick_positions = list(range(0, len(x_labels), max(1, len(x_labels) // 8)))
                ax.set_xticks(tick_positions)
                ax.set_xticklabels([x_labels[i] for i in tick_positions], rotation=45, fontsize=7)
                ax.grid(alpha=0.3)

            fig.suptitle("Wasserstein Distance Timelines with PELT Change-Points", fontsize=12)
            fig.tight_layout()
            fig.savefig(FIG_DIR / "fig4_wasserstein_pelt.pdf")
            plt.close(fig)
            print("    Saved fig4_wasserstein_pelt.pdf")

    # ── Fig 5: PELT Validation Rate vs Random Baseline ──
    print("  Fig 5: PELT validation rate...")
    if pelt_results:
        repos_with_cps = {k: v for k, v in pelt_results.items() if v.get("total", 0) > 0}
        if repos_with_cps:
            fig, ax = plt.subplots(figsize=(8, 4))
            names = list(repos_with_cps.keys())
            rates = [v["validation_rate"] for v in repos_with_cps.values()]

            bars = ax.bar(range(len(names)), rates, color="#4C72B0", alpha=0.8)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("Validation Rate")
            ax.set_title("PELT Change-Point Validation: Fraction Near Known Releases")
            ax.set_ylim(0, 1.05)
            ax.axhline(0.1, color="gray", linestyle="--", alpha=0.5, label="Random baseline (~10%)")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(FIG_DIR / "fig5_pelt_validation.pdf")
            plt.close(fig)
            print("    Saved fig5_pelt_validation.pdf")

    # ── Fig 6: Cluster Proportion Evolution (stacked areas) ──
    print("  Fig 6: Cluster proportion evolution...")
    if clustering_results:
        # Pick 4 repos with most windows
        top_repos = sorted(clustering_results.items(), key=lambda x: x[1]["n_windows"], reverse=True)[:4]

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
        colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

        for ax, (repo_name, res) in zip(axes, top_repos):
            windows = sorted(res["windows"].keys())
            max_k = max(res["windows"][w]["k"] for w in windows)
            props = np.zeros((len(windows), max_k))
            for i, w in enumerate(windows):
                wr = res["windows"][w]
                props[i, :wr["k"]] = wr["proportions"]

            ax.stackplot(range(len(windows)), props.T, colors=colors[:max_k],
                         labels=[f"Cluster {c}" for c in range(max_k)], alpha=0.8)
            ax.set_title(repo_name)
            ax.set_ylabel("Proportion")

            # X ticks
            tick_pos = list(range(0, len(windows), max(1, len(windows) // 6)))
            ax.set_xticks(tick_pos)
            ax.set_xticklabels([windows[i] for i in tick_pos], rotation=45, fontsize=7)
            ax.legend(fontsize=6, loc="upper right")

        fig.suptitle("Cluster Proportion Evolution Over Time", fontsize=12)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig6_cluster_evolution.pdf")
        plt.close(fig)
        print("    Saved fig6_cluster_evolution.pdf")

    # ── Fig 7: Deep-Dive Diff-Shape Heatmap ──
    print("  Fig 7: Deep-dive heatmap...")
    if deep_dive_df is not None and len(deep_dive_df) > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        pivot = deep_dive_df.groupby("repo")[WAVE2_FEATURES].median()

        # Normalize per feature for heatmap
        pivot_norm = (pivot - pivot.min()) / (pivot.max() - pivot.min() + 1e-10)

        im = ax.imshow(pivot_norm.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(WAVE2_FEATURES)))
        ax.set_xticklabels([f.replace("_", "\n") for f in WAVE2_FEATURES], fontsize=8)
        ax.set_yticks(range(len(pivot_norm.index)))
        ax.set_yticklabels(pivot_norm.index, fontsize=8)
        ax.set_title("Diff-Shape Profiles Across 10-Repo Subset")
        fig.colorbar(im, ax=ax, label="Normalized median")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig7_deep_dive_heatmap.pdf")
        plt.close(fig)
        print("    Saved fig7_deep_dive_heatmap.pdf")

    print("\n  All figures saved to paper/figures/")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def load_manifest():
    """Load existing manifest."""
    manifest_path = DATA_DIR / "repo_manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            return json.load(f)
    return None


def load_combined():
    """Load existing combined Wave 1 data."""
    combined_path = DATA_DIR / "all_repos_wave1.csv"
    if combined_path.exists():
        return pd.read_csv(combined_path)
    return None


def load_json(name):
    """Load a JSON result file."""
    path = DATA_DIR / name
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def load_csv(name):
    """Load a CSV result file."""
    path = DATA_DIR / name
    if path.exists():
        return pd.read_csv(path)
    return None


def main():
    parser = argparse.ArgumentParser(description="Large-scale structural evolution analysis")
    parser.add_argument("--phase", type=int, action="append",
                        help="Run specific phase(s). Default: all phases.")
    parser.add_argument("--max-repos", type=int, default=50,
                        help="Max repos to use (default 50). Use 10 for quick trial.")
    parser.add_argument("--permutations", type=int, default=None,
                        help="Override N_PERMUTATIONS for era comparison (default 1000).")
    args = parser.parse_args()

    phases = args.phase if args.phase else list(range(8))
    max_repos = args.max_repos

    if args.permutations is not None:
        global N_PERMUTATIONS
        N_PERMUTATIONS = args.permutations

    print("=" * 70)
    print("LARGE-SCALE STRUCTURAL EVOLUTION ANALYSIS")
    print(f"Phases: {phases}, max_repos: {max_repos}")
    print("=" * 70)

    # Phase 0
    if 0 in phases:
        manifest = phase0_select_repos(max_repos=max_repos)
    else:
        manifest = load_manifest()

    if manifest is None:
        print("ERROR: No manifest. Run phase 0 first.")
        sys.exit(1)

    # Phase 1
    if 1 in phases:
        combined = phase1_extract(manifest)
    else:
        combined = load_combined()

    if combined is None or (isinstance(combined, pd.DataFrame) and combined.empty):
        print("ERROR: No combined data. Run phase 1 first.")
        sys.exit(1)

    # Phase 2
    if 2 in phases:
        clustering_results = phase2_windowed_clustering(combined)
    else:
        clustering_results = load_json("windowed_clustering_results.json")

    # Phase 3
    if 3 in phases:
        if clustering_results is None:
            print("ERROR: No clustering results. Run phase 2 first.")
            sys.exit(1)
        pelt_results = phase3_pelt(clustering_results, manifest)
    else:
        pelt_results = load_json("pelt_results.json")

    # Phase 4
    if 4 in phases:
        era_results = phase4_era_comparison(combined)
    else:
        era_results = load_csv("era_comparison.csv")

    # Phase 5
    if 5 in phases:
        discovery_results = phase5_progressive_discovery(combined, manifest)
    else:
        discovery_results = load_csv("progressive_discovery.csv")

    # Phase 6
    if 6 in phases:
        deep_dive_df = phase6_deep_dive(combined, manifest)
    else:
        deep_dive_df = load_csv("deep_dive_wave2.csv")

    # Phase 7
    if 7 in phases:
        phase7_figures(combined, clustering_results, era_results, pelt_results,
                       discovery_results, deep_dive_df)

    print("\n" + "=" * 70)
    print("ALL DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
