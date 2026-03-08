"""Configuration: target repos, era boundary, metric registry."""

import os
from datetime import datetime

# Era boundary: pre-LLM vs post-LLM
ERA_BOUNDARY = datetime(2023, 1, 1)

# Target repositories for analysis
REPOS = {
    "flask": {
        "url": "https://github.com/pallets/flask.git",
        "language": "python",
    },
    "express": {
        "url": "https://github.com/expressjs/express.git",
        "language": "javascript",
    },
    "django": {
        "url": "https://github.com/django/django.git",
        "language": "python",
    },
    "nextjs": {
        "url": "https://github.com/vercel/next.js.git",
        "language": "javascript",
    },
    "ripgrep": {
        "url": "https://github.com/BurntSushi/ripgrep.git",
        "language": "rust",
    },
}

# Metric registry: defines waves and their metrics
METRIC_REGISTRY = {
    "wave1": {
        "description": "Zero-cost metrics from git log --numstat and message parsing",
        "metrics": [
            "lines_added",
            "lines_deleted",
            "files_changed",
            "add_delete_ratio",
            "commit_msg_length",
            "seconds_since_prev",
            "is_merge",
            "file_ext_count",
            "author_domain",
            "has_coauthor",
        ],
    },
    "wave2": {
        "description": "Light diff parsing (pattern matching on +/- lines)",
        "metrics": [
            "comment_density",
            "import_density",
            "blank_line_ratio",
            "max_hunk_size",
            "mean_line_length",
        ],
    },
    "wave3": {
        "description": "Commit message analysis",
        "metrics": [
            "is_conventional_commit",
            "msg_verbosity",
            "technical_specificity",
            "has_bot_signature",
        ],
    },
    "wave4": {
        "description": "Deep diff analysis",
        "metrics": [
            "cc_added",
            "function_count",
            "indentation_std",
            "diff_entropy",
        ],
    },
}

# Known bot patterns for author classification
BOT_PATTERNS = [
    "dependabot",
    "renovate",
    "github-actions",
    "snyk",
    "[bot]",
    "greenkeeper",
    "depfu",
    "imgbot",
    "codecov",
    "mergify",
]

# Known AI-assisted patterns in Co-authored-by trailers
AI_COAUTHOR_PATTERNS = [
    "copilot",
    "claude",
    "anthropic",
    "openai",
    "cursor",
    "codeium",
    "github-copilot",
    "ai-assistant",
]

# GitHub API configuration
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")

# Event types for ground-truth annotation
EVENT_TYPES = [
    "license_change",
    "community_fork",
    "quality_crisis",
    "breaking_change",
    "major_release",
]

# Clustering parameters
K_RANGE = range(3, 9)  # k ∈ {3, 4, 5, 6, 7, 8}
CONVERGENCE_THRESHOLD = 0.05  # 5% improvement threshold for progressive discovery

# Comment patterns by language
COMMENT_PATTERNS = {
    "python": [r"^\s*#", r'^\s*"""', r"^\s*'''"],
    "javascript": [r"^\s*//", r"^\s*/\*", r"^\s*\*"],
    "rust": [r"^\s*//", r"^\s*/\*", r"^\s*\*"],
}

# Import patterns by language
IMPORT_PATTERNS = {
    "python": [r"^\s*import\s", r"^\s*from\s.*import\s"],
    "javascript": [r"^\s*import\s", r"^\s*const\s.*=\s*require\(", r"^\s*require\("],
    "rust": [r"^\s*use\s", r"^\s*extern\s+crate\s"],
}

# Function definition patterns by language
FUNCTION_PATTERNS = {
    "python": [r"^\s*def\s+\w+", r"^\s*async\s+def\s+\w+"],
    "javascript": [r"^\s*function\s+\w+", r"^\s*(?:const|let|var)\s+\w+\s*=\s*(?:async\s+)?(?:\(|function)"],
    "rust": [r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+\w+"],
}

# Branch/complexity keywords by language
BRANCH_KEYWORDS = {
    "python": ["if ", "elif ", "else:", "for ", "while ", "except ", "try:", "with "],
    "javascript": ["if ", "else if ", "else ", "for ", "while ", "switch ", "case ", "catch ", "try "],
    "rust": ["if ", "else if ", "else ", "for ", "while ", "match ", "loop "],
}
