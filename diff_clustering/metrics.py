"""Metric computations for all four waves."""

import math
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from diff_clustering.config import (
    BRANCH_KEYWORDS,
    COMMENT_PATTERNS,
    FUNCTION_PATTERNS,
    IMPORT_PATTERNS,
)


# ---------------------------------------------------------------------------
# Wave 1: computed columns (ratios, time gaps) — mostly done in extract.py
# This function fills in any remaining Wave 1 derived metrics.
# ---------------------------------------------------------------------------

def compute_wave1_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all Wave 1 metrics are present and computed."""
    df = df.copy()

    # add_delete_ratio already computed in extract, but ensure it exists
    if "add_delete_ratio" not in df.columns:
        total = df["lines_added"] + df["lines_deleted"]
        df["add_delete_ratio"] = np.where(total > 0, df["lines_added"] / total, 0.5)

    # seconds_since_prev already computed in extract
    if "seconds_since_prev" not in df.columns:
        df["seconds_since_prev"] = df.groupby("author_email")["timestamp"].diff().fillna(0)

    return df


# ---------------------------------------------------------------------------
# Wave 2: Light diff parsing
# ---------------------------------------------------------------------------

def compute_wave2_metrics(
    repo_path: str | Path,
    shas: list[str],
    language: str = "python",
) -> pd.DataFrame:
    """Compute Wave 2 metrics by parsing diffs for each commit SHA."""
    repo_path = Path(repo_path)
    records = []

    for sha in shas:
        diff_text = _get_diff(repo_path, sha)
        records.append(_parse_diff_metrics(diff_text, language))

    result = pd.DataFrame(records, index=shas)
    result.index.name = "sha"
    return result.reset_index()


def _get_diff(repo_path: Path, sha: str) -> str:
    """Get the diff for a single commit."""
    result = subprocess.run(
        ["git", "-C", str(repo_path), "diff", f"{sha}~1", sha, "--unified=0"],
        capture_output=True, text=True, timeout=30,
    )
    # For root commits or errors, return empty
    if result.returncode != 0:
        return ""
    return result.stdout


def _parse_diff_metrics(diff_text: str, language: str) -> dict:
    """Extract Wave 2 metrics from a unified diff."""
    added_lines = []
    hunk_sizes = []
    current_hunk_size = 0

    for line in diff_text.split("\n"):
        if line.startswith("@@"):
            if current_hunk_size > 0:
                hunk_sizes.append(current_hunk_size)
            current_hunk_size = 0
        elif line.startswith("+") and not line.startswith("+++"):
            content = line[1:]
            added_lines.append(content)
            current_hunk_size += 1
        elif line.startswith("-") and not line.startswith("---"):
            current_hunk_size += 1

    if current_hunk_size > 0:
        hunk_sizes.append(current_hunk_size)

    total_added = len(added_lines)

    # Comment density
    comment_pats = COMMENT_PATTERNS.get(language, COMMENT_PATTERNS["python"])
    comment_count = sum(
        1 for line in added_lines
        if any(re.search(pat, line) for pat in comment_pats)
    )
    comment_density = comment_count / total_added if total_added > 0 else 0.0

    # Import density
    import_pats = IMPORT_PATTERNS.get(language, IMPORT_PATTERNS["python"])
    import_count = sum(
        1 for line in added_lines
        if any(re.search(pat, line) for pat in import_pats)
    )
    import_density = import_count / total_added if total_added > 0 else 0.0

    # Blank line ratio
    blank_count = sum(1 for line in added_lines if line.strip() == "")
    blank_line_ratio = blank_count / total_added if total_added > 0 else 0.0

    # Max hunk size
    max_hunk_size = max(hunk_sizes) if hunk_sizes else 0

    # Mean line length
    line_lengths = [len(line) for line in added_lines if line.strip()]
    mean_line_length = np.mean(line_lengths) if line_lengths else 0.0

    return {
        "comment_density": comment_density,
        "import_density": import_density,
        "blank_line_ratio": blank_line_ratio,
        "max_hunk_size": max_hunk_size,
        "mean_line_length": mean_line_length,
    }


# ---------------------------------------------------------------------------
# Wave 3: Commit message analysis
# ---------------------------------------------------------------------------

def compute_wave3_metrics(messages: pd.Series) -> pd.DataFrame:
    """Analyze commit messages for structure, verbosity, and bot signals.

    This uses rule-based analysis (no LLM calls needed).
    """
    records = []
    for msg in messages:
        records.append(_analyze_message(msg))
    return pd.DataFrame(records)


def _analyze_message(msg: str) -> dict:
    """Classify a commit message along Wave 3 dimensions."""
    # Conventional commit detection
    conventional_pat = re.compile(
        r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)"
        r"(\(.+\))?!?:\s"
    )
    is_conventional = int(bool(conventional_pat.match(msg)))

    # Verbosity: short (<20 chars), medium (20-80), verbose (80-200), generated (>200)
    msg_len = len(msg)
    if msg_len < 20:
        verbosity = 0  # short
    elif msg_len < 80:
        verbosity = 1  # medium
    elif msg_len < 200:
        verbosity = 2  # verbose
    else:
        verbosity = 3  # generated/very verbose

    # Technical specificity: count technical tokens
    tech_tokens = re.findall(
        r"\b(bug|fix|error|crash|null|undefined|exception|timeout|race|deadlock"
        r"|memory|leak|overflow|api|endpoint|route|handler|middleware|hook"
        r"|component|module|class|function|method|variable|parameter|argument"
        r"|database|query|index|migration|schema|table|column"
        r"|test|spec|assert|mock|stub)\b",
        msg.lower()
    )
    # Normalize: 0 = vague, 1 = somewhat specific, 2 = very specific
    tech_count = len(tech_tokens)
    if tech_count == 0:
        specificity = 0
    elif tech_count <= 2:
        specificity = 1
    else:
        specificity = 2

    # Bot/AI signature detection in message
    bot_phrases = [
        "bump", "auto-merge", "automated", "scheduled",
        "generated by", "created by bot", "dependency update",
    ]
    has_bot_sig = int(any(phrase in msg.lower() for phrase in bot_phrases))

    return {
        "is_conventional_commit": is_conventional,
        "msg_verbosity": verbosity,
        "technical_specificity": specificity,
        "has_bot_signature": has_bot_sig,
    }


# ---------------------------------------------------------------------------
# Wave 4: Deep diff analysis
# ---------------------------------------------------------------------------

def compute_wave4_metrics(
    repo_path: str | Path,
    shas: list[str],
    language: str = "python",
) -> pd.DataFrame:
    """Compute Wave 4 deep diff metrics."""
    repo_path = Path(repo_path)
    records = []

    for sha in shas:
        diff_text = _get_diff(repo_path, sha)
        records.append(_deep_diff_analysis(diff_text, language))

    result = pd.DataFrame(records, index=shas)
    result.index.name = "sha"
    return result.reset_index()


def _deep_diff_analysis(diff_text: str, language: str) -> dict:
    """Extract Wave 4 deep metrics from a unified diff."""
    added_lines = []
    for line in diff_text.split("\n"):
        if line.startswith("+") and not line.startswith("+++"):
            added_lines.append(line[1:])

    # Cyclomatic complexity proxy: count branch keywords in additions
    keywords = BRANCH_KEYWORDS.get(language, BRANCH_KEYWORDS["python"])
    cc_added = sum(
        1 for line in added_lines
        for kw in keywords
        if kw in line
    )

    # Function count: count function definitions in additions
    func_pats = FUNCTION_PATTERNS.get(language, FUNCTION_PATTERNS["python"])
    function_count = sum(
        1 for line in added_lines
        if any(re.search(pat, line) for pat in func_pats)
    )

    # Indentation standard deviation
    indents = []
    for line in added_lines:
        if line.strip():  # skip blank lines
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            indents.append(indent)
    indentation_std = float(np.std(indents)) if indents else 0.0

    # Diff entropy (Shannon entropy of character distribution)
    diff_entropy = _shannon_entropy(diff_text)

    return {
        "cc_added": cc_added,
        "function_count": function_count,
        "indentation_std": indentation_std,
        "diff_entropy": diff_entropy,
    }


def _shannon_entropy(text: str) -> float:
    """Compute Shannon entropy of character distribution."""
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy
