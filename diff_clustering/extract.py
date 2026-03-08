"""Git log/diff extraction → DataFrame with commit metadata and Wave 1 metrics."""

import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# Delimiter unlikely to appear in commit messages
_DELIM = "<<<COMMIT_DELIM>>>"
# Format: hash, author name, author email, unix timestamp, parent hashes, subject, body
_LOG_FORMAT = f"%H{_DELIM}%an{_DELIM}%ae{_DELIM}%at{_DELIM}%P{_DELIM}%s{_DELIM}%b"


def extract_commits(
    repo_path: str | Path,
    since: datetime | None = None,
    until: datetime | None = None,
) -> pd.DataFrame:
    """Extract commits with Wave 1 metrics from a git repository.

    Uses subprocess git log (faster than gitpython for bulk extraction).
    Returns a DataFrame with one row per commit.
    """
    repo_path = Path(repo_path)
    if not (repo_path / ".git").exists():
        raise ValueError(f"Not a git repository: {repo_path}")

    cmd = [
        "git", "-C", str(repo_path),
        "log", "--all",
        f"--format={_LOG_FORMAT}",
        "--numstat",
    ]
    if since:
        cmd.append(f"--since={since.isoformat()}")
    if until:
        cmd.append(f"--until={until.isoformat()}")

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"git log failed: {result.stderr}")

    return _parse_git_log(result.stdout)


def _parse_git_log(raw: str) -> pd.DataFrame:
    """Parse raw git log output into a DataFrame."""
    commits = []
    current_commit = None

    for line in raw.split("\n"):
        if _DELIM in line:
            # Save previous commit
            if current_commit is not None:
                _finalize_commit(current_commit)
                commits.append(current_commit)

            parts = line.split(_DELIM)
            if len(parts) < 7:
                continue

            sha, author_name, author_email, timestamp, parents, subject, body = (
                parts[0], parts[1], parts[2], parts[3], parts[4], parts[5],
                _DELIM.join(parts[6:]),  # body may contain delimiter chars
            )

            current_commit = {
                "sha": sha.strip(),
                "author_name": author_name.strip(),
                "author_email": author_email.strip(),
                "timestamp": int(timestamp.strip()) if timestamp.strip() else 0,
                "parents": parents.strip(),
                "subject": subject.strip(),
                "body": body.strip(),
                "numstat_lines": [],
            }
        elif line.strip() and current_commit is not None:
            # numstat line: "added\tdeleted\tfile"
            match = re.match(r"^(\d+|-)\t(\d+|-)\t(.+)$", line)
            if match:
                current_commit["numstat_lines"].append(
                    (match.group(1), match.group(2), match.group(3))
                )

    # Don't forget the last commit
    if current_commit is not None:
        _finalize_commit(current_commit)
        commits.append(current_commit)

    if not commits:
        return pd.DataFrame()

    df = pd.DataFrame(commits)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Compute time since previous commit (per-author)
    df["seconds_since_prev"] = df.groupby("author_email")["timestamp"].diff().fillna(0)

    return df


def _gini(values: np.ndarray) -> float:
    """Compute Gini coefficient for an array of non-negative values."""
    if len(values) < 2 or values.sum() == 0:
        return 0.0
    sorted_v = np.sort(values)
    n = len(sorted_v)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * sorted_v) / (n * sorted_v.sum()) - (n + 1) / n))


# Test file patterns (language-agnostic)
_TEST_PATTERNS = re.compile(
    r"(^|/)tests?/|_test\.\w+$|test_\w+\.\w+$|\.test\.\w+$|\.spec\.\w+$|_spec\.\w+$",
    re.IGNORECASE,
)


def _finalize_commit(commit: dict) -> None:
    """Compute Wave 1 metrics from numstat lines and message."""
    numstats = commit.pop("numstat_lines")

    # Lines added/deleted (binary files show "-")
    lines_added = sum(int(a) for a, _, _ in numstats if a != "-")
    lines_deleted = sum(int(d) for _, d, _ in numstats if d != "-")

    commit["lines_added"] = lines_added
    commit["lines_deleted"] = lines_deleted
    commit["files_changed"] = len(numstats)

    # Add/delete ratio (handle division by zero)
    total = lines_added + lines_deleted
    commit["add_delete_ratio"] = lines_added / total if total > 0 else 0.5

    # Total churn (lines_added + lines_deleted)
    commit["total_churn"] = total

    # Per-file churn metrics
    file_churns = []
    test_churn = 0
    test_files = []
    for added_str, deleted_str, filepath in numstats:
        fa = int(added_str) if added_str != "-" else 0
        fd = int(deleted_str) if deleted_str != "-" else 0
        fc = fa + fd
        file_churns.append(fc)
        if _TEST_PATTERNS.search(filepath):
            test_churn += fc
            test_files.append(filepath)

    file_churns_arr = np.array(file_churns, dtype=float)
    commit["max_file_churn"] = int(file_churns_arr.max()) if len(file_churns_arr) > 0 else 0
    commit["file_churn_gini"] = _gini(file_churns_arr) if len(file_churns_arr) > 1 else 0.0
    commit["test_ratio"] = test_churn / total if total > 0 else 0.0
    commit["cross_boundary"] = int(len(test_files) > 0 and len(numstats) > len(test_files))

    # Commit message length (subject + body)
    full_msg = commit["subject"] + " " + commit["body"]
    commit["commit_msg_length"] = len(full_msg.strip())

    # Is merge commit (more than one parent)
    commit["is_merge"] = int(len(commit["parents"].split()) > 1)

    # File extension count
    extensions = set()
    for _, _, filepath in numstats:
        ext = Path(filepath).suffix.lower()
        if ext:
            extensions.add(ext)
    commit["file_ext_count"] = len(extensions)

    # Store file paths for later wave processing
    commit["file_paths"] = [fp for _, _, fp in numstats]

    # Author domain
    email = commit["author_email"]
    commit["author_domain"] = email.split("@")[-1] if "@" in email else ""

    # Co-authored-by detection
    coauthors = _extract_coauthors(commit["body"])
    commit["coauthors"] = coauthors
    commit["has_coauthor"] = int(len(coauthors) > 0)


def _extract_coauthors(body: str) -> list[str]:
    """Extract Co-authored-by trailers from commit body."""
    pattern = re.compile(r"Co-authored-by:\s*(.+)", re.IGNORECASE)
    return pattern.findall(body)
