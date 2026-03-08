#!/usr/bin/env python3
"""Full-history dashboard comparing supabase, spring-boot, known license-changed
repos, a false positive, and normal healthy repos — all on one figure.

Goal: visually show whether supabase/spring-boot current signals are outliers
compared to normal repos and known pre-license-change patterns.
"""

import csv
import os
import re
import subprocess
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

WAVE1_CSV = "data/large_scale/all_repos_wave1.csv"
REPOS_DIR = "data/license_risk/repos"
OUTPUT_DIR = "data/license_risk"

# Groups of repos to plot
GROUPS = {
    "license_changed": {
        "repos": ["redis", "terraform"],
        "color": "#d62728",
        "style": "-",
        "label_suffix": "",
        "events": {
            "redis": {"quarter": "2024-Q1", "label": "SSPL"},
            "terraform": {"quarter": "2023-Q3", "label": "BSL"},
        },
    },
    "at_risk": {
        "repos": ["spring-boot"],
        "color": "#ff7f0e",
        "style": "-",
        "label_suffix": "",
        "events": {
            "spring-boot": {"quarter": "2025-Q2", "label": "OSS pullback"},
        },
    },
    "at_risk_clone": {
        # supabase is only in the clones, not in Wave 1
        "repos": ["supabase/supabase"],
        "color": "#e377c2",
        "style": "-",
        "label_suffix": "",
        "events": {
            "supabase/supabase": {"quarter": "2025-Q2", "label": "Series D"},
        },
    },
    "false_positive": {
        "repos": ["core"],  # home-assistant/core in Wave 1
        "color": "#1f77b4",
        "style": "--",
        "label_suffix": " (false pos.)",
        "events": {},
    },
    "healthy": {
        "repos": ["flask", "django", "prometheus"],
        "color": "#2ca02c",
        "style": ":",
        "label_suffix": " (healthy)",
        "events": {},
    },
}

# Display names
DISPLAY_NAMES = {
    "redis": "Redis",
    "terraform": "Terraform",
    "spring-boot": "Spring Boot",
    "supabase/supabase": "Supabase",
    "core": "Home Assistant",
    "flask": "Flask",
    "django": "Django",
    "prometheus": "Prometheus",
}

TEST_PATTERNS = re.compile(
    r"(^|/)tests?/|_test\.|\.test\.|test_|_spec\.|\.spec\.|spec_|__tests__/",
    re.IGNORECASE,
)


def quarter_sort_key(q):
    year, qn = q.split("-Q")
    return int(year) * 4 + int(qn)


def quarter_from_date(date_str):
    y, m, _ = date_str.split("-")
    q = (int(m) - 1) // 3 + 1
    return f"{y}-Q{q}"


def load_wave1_quarterly(repo_name):
    """Load per-quarter medians from Wave 1 CSV."""
    quarters = defaultdict(lambda: defaultdict(list))
    quarter_authors = defaultdict(set)

    with open(WAVE1_CSV) as f:
        for row in csv.DictReader(f):
            if row.get("repo", "") != repo_name:
                continue
            q = row.get("window", "")
            if not q:
                continue
            for metric in [
                "total_churn", "files_changed", "add_delete_ratio",
                "ext_count", "max_file_churn", "file_churn_gini", "test_ratio",
            ]:
                try:
                    quarters[q][metric].append(float(row[metric]))
                except (KeyError, ValueError):
                    pass
            # Track authors for contributor count
            author = row.get("author_email", "")
            if author:
                quarter_authors[q].add(author)

    result = {}
    for q in sorted(quarters.keys(), key=quarter_sort_key):
        result[q] = {}
        for metric in quarters[q]:
            vals = quarters[q][metric]
            result[q][metric] = float(np.median(vals)) if vals else 0.0
        result[q]["contributors"] = len(quarter_authors.get(q, set()))
        result[q]["n_commits"] = len(quarters[q].get("total_churn", []))
    return result


def extract_from_clone(repo_key):
    """Extract from bare clone (for supabase)."""
    owner, name = repo_key.split("/")
    repo_dir = os.path.join(REPOS_DIR, f"{owner}__{name}")
    if not os.path.exists(repo_dir):
        return {}

    cmd = [
        "git", "-C", repo_dir, "log",
        "--format=%H %aI %ae", "--numstat", "--no-merges",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return {}

    quarters = defaultdict(lambda: defaultdict(list))
    quarter_authors = defaultdict(set)
    current_date = None
    current_author = None
    adds = dels = 0
    file_churns = []
    exts = set()
    n_files = 0
    test_adds = test_dels = 0

    def flush():
        nonlocal current_date, current_author, adds, dels, file_churns, exts, n_files
        nonlocal test_adds, test_dels
        if current_date is None or adds + dels == 0:
            current_date = current_author = None
            adds = dels = n_files = test_adds = test_dels = 0
            file_churns = []
            exts = set()
            return
        q = quarter_from_date(current_date)
        total = adds + dels
        if current_author:
            quarter_authors[q].add(current_author)
        quarters[q]["total_churn"].append(total)
        quarters[q]["files_changed"].append(n_files)
        quarters[q]["add_delete_ratio"].append(adds / total)
        quarters[q]["ext_count"].append(len(exts))
        quarters[q]["max_file_churn"].append(max(file_churns) if file_churns else 0)
        if len(file_churns) > 1:
            arr = np.array(sorted(file_churns), dtype=float)
            n = len(arr)
            idx = np.arange(1, n + 1)
            gini = (2 * np.sum(idx * arr) - (n + 1) * np.sum(arr)) / (n * np.sum(arr))
            quarters[q]["file_churn_gini"].append(max(0, gini))
        else:
            quarters[q]["file_churn_gini"].append(0.0)
        quarters[q]["test_ratio"].append((test_adds + test_dels) / total if total > 0 else 0)
        current_date = current_author = None
        adds = dels = n_files = test_adds = test_dels = 0
        file_churns = []
        exts = set()

    for line in result.stdout.split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 40 and "T" in parts[1]:
            flush()
            current_date = parts[1][:10]
            current_author = parts[2] if len(parts) > 2 else None
            continue
        tab_parts = line.split("\t")
        if len(tab_parts) == 3:
            a, d, path = tab_parts
            if a == "-" or d == "-":
                continue
            try:
                a_int, d_int = int(a), int(d)
            except ValueError:
                continue
            adds += a_int
            dels += d_int
            n_files += 1
            file_churns.append(a_int + d_int)
            ext = os.path.splitext(path)[1]
            if ext:
                exts.add(ext)
            if TEST_PATTERNS.search(path):
                test_adds += a_int
                test_dels += d_int
    flush()

    out = {}
    for q in sorted(quarters.keys(), key=quarter_sort_key):
        out[q] = {}
        for metric in quarters[q]:
            vals = quarters[q][metric]
            out[q][metric] = float(np.median(vals)) if vals else 0.0
        out[q]["contributors"] = len(quarter_authors.get(q, set()))
        out[q]["n_commits"] = len(quarters[q].get("total_churn", []))
    return out


def build_all_data():
    """Load all repos' quarterly data."""
    all_data = {}
    for group_name, group in GROUPS.items():
        for repo in group["repos"]:
            print(f"  Loading {repo}...")
            if group_name == "at_risk_clone":
                all_data[repo] = extract_from_clone(repo)
            else:
                all_data[repo] = load_wave1_quarterly(repo)
            print(f"    → {len(all_data[repo])} quarters")
    return all_data


def quarters_to_relative(quarters, anchor_q=None):
    """Convert quarter labels to relative indices from anchor."""
    if anchor_q and anchor_q in quarters:
        anchor_idx = quarters.index(anchor_q)
        return [i - anchor_idx for i in range(len(quarters))]
    return list(range(len(quarters)))


def zscore_series(vals):
    """Normalize a series to z-scores (std devs from its own mean)."""
    arr = np.array(vals, dtype=float)
    mu = np.mean(arr)
    sd = np.std(arr)
    if sd < 1e-9:
        return np.zeros_like(arr)
    return (arr - mu) / sd


def plot_dashboard(all_data):
    """Create the full-history comparison dashboard."""
    metrics = [
        ("total_churn", "Median Churn"),
        ("file_churn_gini", "Churn Concentration (Gini)"),
        ("max_file_churn", "Max Single-File Churn"),
        ("contributors", "Contributors"),
    ]

    # ── Figure 1: Full history, z-score normalized ──
    # Only show last 20 quarters so x-axis is readable
    MAX_Q = 20

    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    fig.suptitle(
        "Full History Dashboard (z-score normalized, last 20 quarters)\n"
        "Each repo normalized to its own mean/std — values show standard deviations from normal",
        fontsize=13, fontweight="bold", y=1.02,
    )

    legend_handles = []
    # Per-repo distinct line styles within groups for clarity
    repo_styles = {
        "redis": ("o-", 2.5),
        "terraform": ("s-", 2.5),
        "spring-boot": ("D-", 2.5),
        "supabase/supabase": ("^-", 2.5),
        "core": ("x--", 1.5),
        "flask": ("+:", 1.0),
        "django": ("1:", 1.0),
        "prometheus": ("2:", 1.0),
    }

    for idx, (metric, ylabel) in enumerate(metrics):
        ax = axes[idx // 2][idx % 2]

        for group_name, group in GROUPS.items():
            for repo in group["repos"]:
                if repo not in all_data or not all_data[repo]:
                    continue
                data = all_data[repo]
                quarters = sorted(data.keys(), key=quarter_sort_key)
                all_vals = [data[q].get(metric, 0) for q in quarters]

                if len(all_vals) < 4:
                    continue

                # Z-score using full history, then trim to last MAX_Q
                z_all = zscore_series(all_vals)
                if len(quarters) > MAX_Q:
                    quarters = quarters[-MAX_Q:]
                    z_vals = z_all[-MAX_Q:]
                else:
                    z_vals = z_all

                display_name = DISPLAY_NAMES.get(repo, repo)
                style_str, lw = repo_styles.get(repo, (".-", 1.0))
                alpha = 1.0 if group_name in ("license_changed", "at_risk", "at_risk_clone") else 0.5

                line, = ax.plot(
                    range(len(quarters)), z_vals,
                    style_str,
                    color=group["color"],
                    linewidth=lw,
                    markersize=5 if lw > 1.5 else 3,
                    alpha=alpha,
                    label=display_name + group.get("label_suffix", ""),
                )

                if idx == 0:
                    legend_handles.append(line)

                # Mark events with vertical line + triangle
                events = group.get("events", {})
                if repo in events:
                    eq = events[repo]["quarter"]
                    if eq in quarters:
                        ei = quarters.index(eq)
                        ax.axvline(ei, color=group["color"],
                                   linestyle=":", linewidth=1.5, alpha=0.6)
                        ax.plot(ei, z_vals[ei], "v", color=group["color"],
                                markersize=14, zorder=10, markeredgecolor="black",
                                markeredgewidth=0.5)
                        # Annotate on churn panel only
                        if idx == 0:
                            ax.annotate(
                                f"{display_name}\n{events[repo]['label']}",
                                xy=(ei, z_vals[ei]),
                                xytext=(8, 12),
                                textcoords="offset points",
                                fontsize=7, fontweight="bold",
                                color=group["color"],
                                ha="left",
                                bbox=dict(boxstyle="round,pad=0.3",
                                          facecolor="white",
                                          edgecolor=group["color"], alpha=0.9),
                            )

        # Reference lines
        ax.axhline(0, color="gray", linewidth=0.8, alpha=0.5)
        ax.axhline(2, color="red", linewidth=0.5, linestyle="--", alpha=0.3)
        ax.axhline(-2, color="red", linewidth=0.5, linestyle="--", alpha=0.3)
        ax.axhspan(2, ax.get_ylim()[1] if ax.get_ylim()[1] > 2 else 4,
                    alpha=0.05, color="red")
        ax.axhspan(ax.get_ylim()[0] if ax.get_ylim()[0] < -2 else -4, -2,
                    alpha=0.05, color="red")

        ax.set_ylabel(f"{ylabel}\n(z-score: σ from mean)", fontsize=9)
        ax.set_xticks(range(len(quarters)))
        ax.set_xticklabels(quarters, rotation=45, ha="right", fontsize=6)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(ylabel, fontsize=11, fontweight="bold")

    seen = set()
    unique_handles = []
    for h in legend_handles:
        lab = h.get_label()
        if lab not in seen:
            seen.add(lab)
            unique_handles.append(h)

    fig.legend(
        handles=unique_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        fontsize=9,
        frameon=True,
        fancybox=True,
        shadow=True,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf_path = os.path.join(OUTPUT_DIR, "fig_full_history_dashboard.pdf")
    png_path = os.path.join(OUTPUT_DIR, "fig_full_history_dashboard.png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=150)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"\nSaved: {pdf_path}")
    print(f"Saved: {png_path}")

    # ── Figure 2: Event-aligned, one row per at-risk repo ──
    # Each row = one at-risk repo, each column = one metric
    # Reference: gray band = envelope of known license-change repos (redis, terraform)
    #            green band = envelope of healthy repos (flask, django, prometheus)
    # The at-risk repo is drawn as a bold colored line on top.

    WINDOW = 8
    plot_metrics_aligned = [
        ("total_churn", "Churn"),
        ("file_churn_gini", "Gini"),
        ("max_file_churn", "Max File Churn"),
        ("contributors", "Contributors"),
    ]

    # Repos to feature (one per row)
    featured = [
        {"repo": "supabase/supabase", "anchor": "2025-Q2", "color": "#e377c2",
         "label": "Supabase", "risk": "MEDIUM"},
        {"repo": "spring-boot", "anchor": "2025-Q2", "color": "#ff7f0e",
         "label": "Spring Boot", "risk": "HIGH"},
        {"repo": "core", "anchor": "2025-Q1", "color": "#1f77b4",
         "label": "Home Assistant (false positive)", "risk": "NONE"},
    ]

    # Reference repos for bands
    ref_license = [
        {"repo": "redis", "anchor": "2024-Q1"},
        {"repo": "terraform", "anchor": "2023-Q3"},
    ]
    ref_healthy = [
        {"repo": "flask", "anchor": "2025-Q1"},
        {"repo": "django", "anchor": "2025-Q1"},
        {"repo": "prometheus", "anchor": "2025-Q1"},
    ]

    def get_aligned_zscore(repo, anchor, metric, window):
        """Get z-score values aligned to anchor quarter."""
        if repo not in all_data or not all_data[repo]:
            return None, None
        data = all_data[repo]
        quarters = sorted(data.keys(), key=quarter_sort_key)
        all_vals = [data[q].get(metric, 0) for q in quarters]
        if len(all_vals) < 4:
            return None, None
        z_all = zscore_series(all_vals)

        if anchor not in quarters:
            anchor_key = quarter_sort_key(anchor)
            closest = min(quarters, key=lambda q: abs(quarter_sort_key(q) - anchor_key))
            anchor = closest

        anchor_idx = quarters.index(anchor)
        start = max(0, anchor_idx - window)
        end = min(len(quarters), anchor_idx + window + 1)
        z_window = z_all[start:end]
        relative_x = list(range(-(anchor_idx - start), end - anchor_idx))
        return relative_x, list(z_window)

    n_rows = len(featured)
    n_cols = len(plot_metrics_aligned)
    fig2, axes2 = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows + 1))

    for row_idx, feat in enumerate(featured):
        for col_idx, (metric, col_title) in enumerate(plot_metrics_aligned):
            ax = axes2[row_idx][col_idx]

            # 1) Compute healthy band (min/max envelope of healthy repos)
            healthy_curves = []
            for ref in ref_healthy:
                rx, rz = get_aligned_zscore(ref["repo"], ref["anchor"], metric, WINDOW)
                if rx is not None:
                    healthy_curves.append((rx, rz))

            if healthy_curves:
                # Interpolate all onto common x range
                all_x = set()
                for rx, _ in healthy_curves:
                    all_x.update(rx)
                common_x = sorted(all_x)
                interp_vals = []
                for rx, rz in healthy_curves:
                    x_to_z = dict(zip(rx, rz))
                    interp_vals.append([x_to_z.get(x, np.nan) for x in common_x])
                arr = np.array(interp_vals)
                h_min = np.nanmin(arr, axis=0)
                h_max = np.nanmax(arr, axis=0)
                ax.fill_between(common_x, h_min, h_max, alpha=0.15, color="#2ca02c",
                                label="Healthy repos range" if row_idx == 0 and col_idx == 0 else None)

            # 2) Draw individual license-change reference lines (no band — n=2 is too few)
            for ref in ref_license:
                rx, rz = get_aligned_zscore(ref["repo"], ref["anchor"], metric, WINDOW)
                if rx is not None:
                    name = DISPLAY_NAMES.get(ref["repo"], ref["repo"])
                    ax.plot(rx, rz, "--", color="#d62728", linewidth=1.2, alpha=0.6,
                            label=name if row_idx == 0 and col_idx == 0 else None)
                    if rz:
                        ax.annotate(name, xy=(rx[-1], rz[-1]),
                                    fontsize=6, color="#d62728", alpha=0.7,
                                    xytext=(4, 0), textcoords="offset points",
                                    va="center")

            # 3) Draw the featured repo as bold line
            fx, fz = get_aligned_zscore(feat["repo"], feat["anchor"], metric, WINDOW)
            if fx is not None:
                ax.plot(fx, fz, "o-", color=feat["color"], linewidth=3,
                        markersize=6, zorder=10,
                        label=feat["label"] if col_idx == 0 else None)
                # Direct label at the last point
                ax.annotate(
                    feat["label"],
                    xy=(fx[-1], fz[-1]),
                    fontsize=8, fontweight="bold", color=feat["color"],
                    xytext=(6, 0), textcoords="offset points",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor=feat["color"], alpha=0.8),
                )

            # 4) T=0 line
            ax.axvline(0, color="black", linestyle="--", linewidth=2, alpha=0.7)
            ax.axhline(0, color="gray", linewidth=0.5, alpha=0.4)

            # Labels
            if row_idx == 0:
                ax.set_title(col_title, fontsize=12, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{feat['label']}\n(Risk: {feat['risk']})\n\nz-score",
                              fontsize=9, fontweight="bold")
            else:
                ax.set_ylabel("z-score", fontsize=8)
            if row_idx == n_rows - 1:
                ax.set_xlabel("Quarters relative to event (T=0)", fontsize=9)

            ax.grid(axis="y", alpha=0.3)
            ax.set_xlim(-WINDOW - 0.5, WINDOW + 2)

            # T=0 label
            if col_idx == n_cols - 1:
                ax.annotate("T=0\n(event)", xy=(0, ax.get_ylim()[1]),
                            fontsize=7, ha="center", va="top", color="black",
                            fontweight="bold")

    # Single legend at bottom
    handles, labels = axes2[0][0].get_legend_handles_labels()
    fig2.legend(handles, labels, loc="lower center", ncol=4, fontsize=9,
                bbox_to_anchor=(0.5, -0.02), frameon=True, fancybox=True)

    fig2.suptitle(
        "Event-Aligned Comparison: At-Risk Repos vs Known License Changes vs Healthy Baselines\n"
        "Green band = healthy repo range  |  Dashed red = known license changes (Redis, Terraform)  |  T=0 = event quarter",
        fontsize=12, fontweight="bold",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    pdf_path2 = os.path.join(OUTPUT_DIR, "fig_event_aligned_dashboard.pdf")
    png_path2 = os.path.join(OUTPUT_DIR, "fig_event_aligned_dashboard.png")
    fig2.savefig(pdf_path2, bbox_inches="tight", dpi=150)
    fig2.savefig(png_path2, bbox_inches="tight", dpi=150)
    plt.close(fig2)
    print(f"Saved: {pdf_path2}")
    print(f"Saved: {png_path2}")


if __name__ == "__main__":
    all_data = build_all_data()
    plot_dashboard(all_data)
