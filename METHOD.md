# Evidence-Based Structural Analysis of Code Changes

## What This Method Does

We analyze the **structural shape** of commits across 59 open-source repositories (673,484 commits) to discover what measurable patterns exist in how software changes — without predefined notions of "good" or "bad" code quality.

## Key Bias Corrections

Our initial analysis imposed a quality framework (test discipline, change focus, debt rate) that was **circular** — it defined "good" then measured compliance with its own definition. We identified and corrected three critical biases:

### 1. Test Metrics Confounded with Commit Size
The co-occurrence of tests and cross-boundary changes (lift=2.6×) **vanishes entirely** when controlling for commit size. For large commits (>5 files), the lift drops to 1.0. The apparent relationship is an artifact: single-file test edits are mechanically cross-boundary (touching test = touching a different domain).

### 2. Language Culture ≠ Quality
Java repos average 65% test-touching commits; C repos average 23%. But eta² decomposition shows language explains only 3.9% of test_ratio variance vs 10.6% for individual project. Both are tiny compared to within-project variance (89.4%). Measuring test rates as "quality" mostly measures whether the project is Java or C.

### 3. 99% of Variance Is Within-Repo
For the fundamental size metrics (total_churn, files_changed, max_file_churn), only 0.1-0.2% of variance is between repos. The other 99.8% is within-repo variation between commits. Any framework comparing repo averages is comparing signal in the noise floor.

## What Actually Discriminates Repos

Only three features have meaningful between-repo variance:
- **test_ratio** (eta²=10.6%) — but partially confounded with language culture
- **cross_boundary** (eta²=8.4%) — but partially confounded with project structure
- **file_churn_gini** (eta²=7.2%) — genuine structural signal about how concentrated work is

## Method: Evidence-Based Approach

### Scale-Free Metrics
Instead of raw values, we compute scale-free ratios that are meaningful regardless of project size:
- **Tail heaviness**: p99/p50 ratio of total_churn (range: 25× for sqlite to 3,700× for guava)
- **Single-file commit rate**: fraction of commits touching exactly one file
- **Churn concentration**: Gini coefficient on multi-file commits only (excludes meaningless gini=0 for 1-file commits)
- **Pure-add/pure-delete rates**: fraction of commits that only add or only remove code

### Distributional Signatures
For each repo, we capture the full distribution shape (percentiles 10/25/50/75/90, skewness, kurtosis, coefficient of variation, interquartile range) across all 8 features. This gives 72 distributional features per repo. Cosine similarity on these signatures produces mean=0.804 (std=0.160), far more discriminating than centroids which were 0.94-1.00.

### Co-occurrence Lift Analysis
For each pair of binarized features, we compute lift = P(A∩B)/(P(A)×P(B)). This captures how features relate within a repo's commits — the "working style" signature. We use **repo-specific medians** for binarization (not global), avoiding the bias of applying one repo's scale to another.

### Correlation Fingerprints
For each repo, we compute the full Spearman rank correlation matrix between all 8 features (28 pairs). We flatten this into a vector and compute cosine similarity between repos. This captures **higher-level structural similarity** — repos that have similar internal feature interdependencies regardless of scale. Mean fingerprint similarity = 0.945 (std=0.043). Same-language repos are slightly more similar (0.956 vs 0.944, KS p<0.0001), but the difference is small — correlation structure is more project-specific than language-specific.

Most variable correlation pair across repos: total_churn + add_delete_ratio (range=0.971) — some repos show negative correlation (large commits are more balanced), others positive.

### Size-Stratified Co-occurrence
To confirm confounders, we stratify all commits by size (1 file, 2-5 files, >5 files) and recompute co-occurrence lifts:
- **test_ratio + cross_boundary**: lift = 1.0x for BOTH 1-file and >5-file commits. The 2.6x global lift is entirely a Simpson's paradox from mixing size strata.
- **total_churn + file_churn_gini**: lift = 1.4x even for >5-file commits — this is a genuine structural relationship (large commits tend to concentrate churn).

### Project Direction Compass
For each repo, we build a 4D "direction compass" from Theil-Sen temporal trends:
- **Scatter** (↑ = commits touch more files): from single_file_rate trend, flipped
- **Integration** (↑ = more test-touching): from test_touching_rate trend
- **Maturation** (↑ = less pure addition): from pure_add_rate trend, flipped
- **Complexity** (↑ = more bursty): from tail_heaviness trend

Only significant trends (p<0.05, |rho|>0.3) contribute. Direction magnitude = L2 norm of the 4D vector. Repos with magnitude=0 are "stationary" (10/56 repos, including go, kubernetes, spark).

Key finding: **Scatter and Integration are correlated** (rho=0.597, p=0.015). Repos that evolve toward more scattered commits also evolve toward more test integration. This suggests a common maturation pathway.

### Temporal Evolution (Theil-Sen Robust Regression)
For each repo, we divide history into quarters and compute scale-free metrics per quarter. Theil-Sen slope estimator (robust to outliers) + Spearman rank correlation measures the direction and strength of temporal trends.

## Findings

### Finding 1: Universal Temporal Trends
Across 56 repos with sufficient history (≥8 quarters):

| Metric | Direction | Repos Increasing | Repos Decreasing | Interpretation |
|--------|-----------|----------------:|------------------:|----------------|
| Single-file rate | **DOWN** | 7 | **19** | Commits touch more files over time |
| Test-touching rate | **UP** | **24** | 7 | More test activity over time |
| Cross-boundary rate | **UP** | **18** | 7 | More src+test combined commits |
| Pure-addition rate | **DOWN** | 5 | **17** | Less pure new code, more modification |
| Tail heaviness | UP | 12 | 4 | More extreme commits appearing |
| Churn concentration | Mixed | 8 | 12 | No consensus |
| Median churn | Mixed | 16 | 14 | No consensus |

The strongest universal trends: projects evolve toward **more scattered commits** (touching more files), **more test integration**, and **less pure addition** (more refactoring/modification). These trends are present across languages, project sizes, and domains.

### Finding 2: Repos Don't Form Clean Clusters
k-means on the combined feature space (distributional signatures + co-occurrence lifts + correlation structure) gives a best silhouette of only 0.166 (k=2). This is **honestly low** — repos exist on a continuum, not in discrete groups. Any quality framework that claims clean separation is overclaiming.

The k=2 split is primarily driven by **file_churn_gini** (effect size 0.88). This separates repos where churn is concentrated in a few files vs spread across many — a structural property, not a quality judgment.

### Finding 3: Temporal Drift Varies Enormously
The cosine distance between a repo's first-half and second-half distributional signatures ranges from 0.001 (very stable) to 0.057 (hyper, which underwent a major architectural shift). The most structurally volatile repos: hyper (0.057), nest (0.049), json (0.016), guava (0.016), httpx (0.015).

### Finding 4: Correlation Fingerprints Capture Deeper Similarity
Cosine similarity on flattened per-repo Spearman correlation matrices (mean=0.945) provides a higher-level similarity measure than distributional signatures. Same-language repos are slightly more similar (0.956 vs 0.944), but the effect is small — structural interdependencies are more project-specific than language-specific. The most variable correlation across repos is total_churn + add_delete_ratio (range=0.971).

### Finding 5: Project Direction Compass
The 4D direction compass reveals that repos follow different evolution pathways:
- **Most changing**: WSL (|dir|=1.34), redis (1.30), llama.cpp (1.22)
- **Stationary**: go, kubernetes, spark, ripgrep (|dir|=0) — stable development patterns
- **Scatter↔Integration correlation** (rho=0.597, p=0.015): repos that evolve toward more scattered commits also evolve toward more test integration, suggesting a common maturation pathway

### Finding 6: The Most Informative Repo Fingerprint
The most discriminating dimension is not any single metric, but the **tail heaviness** of total_churn (CV=5.38 across repos for cross_boundary, but the tail index has more practical meaning). The landscape plot (Fig 3) shows repos arranged by:
- Single-file rate × Test rate (project culture)
- Tail heaviness × Gini (structural complexity)
- Median churn × Temporal drift (evolution pattern)

### Finding 7: Larger Repos Are More Structurally Stable
Repo size (total commits) negatively correlates with temporal drift (rho=-0.391, p=0.002). This is partly statistical (larger samples are more stable) but also suggests that popular, well-maintained projects settle into consistent structural patterns.

### Finding 8: Feature Stability Hierarchy
Not all features are equally stable across time windows:
- **Most stable**: add_delete_ratio (CV=0.133), ext_count (0.217), files_changed (0.356)
- **Least stable**: cross_boundary (CV=3.106), test_ratio (2.872), file_churn_gini (0.959)

This means test_ratio and cross_boundary fluctuate wildly between quarters — they are poor candidates for repo-level comparisons but good indicators of temporal evolution.

### Finding 9: Initial Test Rate Predicts Stability
Repos that start with high test-touching rates show lower direction magnitude (rho=-0.305, p=0.022). Projects that establish test practices early are less likely to undergo structural evolution — they've already settled.

### Finding 10: Language-Specific Evolution Rates
C++ repos evolve fastest (mean|dir|=0.897, all 8 active). Java repos are most static (mean|dir|=0.344, 2/5 active). Python and JavaScript repos are consistently active (9/9 and 9/9 respectively).

### Finding 11: 21 of 28 Co-occurrence Pairs Are Universal
75% of feature co-occurrence relationships hold across >80% of repos. These are fundamental mechanics of how code changes work:
- **100% universal**: total_churn+files_changed, total_churn+max_file_churn, files_changed+ext_count, files_changed+file_churn_gini, ext_count+file_churn_gini (all positive lifts)
- **Project-specific** (no consensus): all pairs involving add_delete_ratio — whether large commits are additions vs balanced is entirely project/culture-specific

### Finding 12: Direction Clustering Works Better Than Static Clustering
Clustering repos by their compass direction vectors (how they evolve) yields silhouette=0.396, far better than static clustering (0.166). Five evolution archetypes:
- **Broadening** (20 repos): more scattered, more integrated, maturing
- **Test-integrating** (9 repos): primarily increasing test activity
- **Focusing** (5 repos): becoming MORE concentrated, more complex
- **De-integrating** (7 repos): decreasing test integration
- **Rejuvenating** (5 repos): increasing pure addition

### Finding 13: No Structural Property Predicts Transitions
All correlations between first-half structural properties and drift magnitude are weak (max |rho|=0.20, all p>0.1). Structural transitions are triggered by external events, not inherent structural tendencies.

### Finding 14: Actionable Review Risk Signals
Four structural patterns indicate review-worthy commits:
- **Scattered untested**: multi-file commits with no test coverage (median=9.9%)
- **Concentrated untested**: high-Gini commits without tests (median=3.7%)
- **Large untested**: high-churn commits without tests (median=3.6%)
- **Large single-file**: high max_file_churn in 1-file commits (median=1.2%)

These are NOT quality labels — they are actionable signals for review prioritization. TortoiseGit and guava have 43% of commits flagged; caddy and WSL have <10%.

### Finding 15: Universal Co-occurrences Are Stable Across Eras
Splitting data at January 2023 and recomputing per-repo co-occurrence universality: pre-2023 has 21/28 universal pairs, post-2023 has 19/28. Of these, 19 are stable across both eras — the same co-occurrence relationships hold before and after the AI tooling boundary. Two pairs lost universality post-2023, zero gained. The fundamental mechanics of code changes are remarkably time-invariant.

### Finding 16: Repos Evolve Independently
Cross-repo temporal synchronization analysis (1,703 repo pairs, Spearman correlation on per-window median total_churn): mean rho = 0.004 (std=0.318). Only 16.8% of pairs show positive correlation (rho>0.3), 16.3% negative — indistinguishable from random. Repos do NOT evolve together; structural evolution is driven by project-internal events, not by shared external forces.

### Finding 17: Multi-Layer Similarity Network
Combining distributional similarity (40%), correlation fingerprint similarity (30%), and direction compass similarity (30%) into a unified network reveals nearest neighbors that cut across languages: caddy↔express (0.986), WSL↔nhibernate-core (0.987), angular↔rust (0.909). The similarity measure captures structural working-style similarity independent of language and domain.

### Finding 18: Direction × Risk Interplay
Evolution archetypes predict review risk levels: the "maturation" cluster (repos decreasing pure addition — aspnetcore, django, kafka, pandas, subversion) has the lowest mean risk at 14.3%. The "broadening" cluster (repos becoming more scattered and integrated) averages 22.9%. However, direction magnitude itself does not significantly predict risk (rho=0.093, p=0.54) — it's the *type* of evolution, not its speed, that relates to risk.

### Finding 19: Universal Power Law of Commit Sizes (alpha ≈ 2.0)
Commit size distributions (total_churn) follow a Pareto power law with remarkably consistent tail exponent: alpha = 2.01 ± 0.19 (CV = 9.3%). This is the same exponent as Zipf's law for city sizes and word frequencies. C++ has the heaviest tails (alpha=1.87), Python the lightest (alpha=2.13). Language explains 21.3% of alpha variance. This is the most universal structural constant found in this study.

### Finding 20: Language-Specific Co-occurrence Structure
While 75% of co-occurrence pairs are universal, the remaining pairs show clear language-specific patterns. The most language-specific pair is test_ratio+cross_boundary (range=2.48): in C++ repos, test-touching and cross-boundary commits strongly co-occur (+1.47 lift deviation), while in Java repos they anti-co-occur (-1.00). This reflects language culture differences in test organization.

### Finding 21: Structural Maturity Index
Measuring where each repo sits along the universal evolution trajectory (scatter, integration, maturation, balance) gives a non-circular maturity index. Most mature: sqlite (0.786), react (0.761), kafka (0.739). Least mature: fastapi (0.275), hyper (0.469), redis (0.494). Java repos are most mature on average (0.695), C and Python least (0.583-0.586). Maturity does NOT predict direction magnitude (rho=-0.13, p=0.34) — mature repos can still be actively evolving.

## What We Cannot Measure

From Wave 1 metrics (git log --numstat) alone:
- **Code quality** — we see commit shapes, not code content
- **Technical debt** — requires understanding semantics, not just file counts
- **Developer skill** — commit patterns reflect culture and tooling, not ability
- **AI vs human authorship** — structural differences exist but confounders prevent attribution

## Practical Application

What this method CAN do for a new repo:
1. **Fingerprint the development style** — single-file vs scattered, test-integrated vs test-separate, bursty vs regular
2. **Detect structural shifts** — when did the commit patterns change? (PELT change-points on Wasserstein distance)
3. **Track temporal trends** — is the project becoming more scattered? More test-integrated? More bursty?
4. **Flag anomalous periods** — quarters where the distributional signature deviates significantly from the repo's baseline
5. **Compare to the 59-repo population** — where does this repo sit on the landscape?
6. **Find structurally similar projects** — multi-layer similarity network identifies nearest neighbors across languages
7. **Classify evolution archetype** — broadening, test-integrating, focusing, de-integrating, or rejuvenating
8. **Predict review risk** — flag commits that need close review based on four non-circular structural patterns

## Data
- 59 repositories, 673,484 commits
- 8 languages: Python, JavaScript, Go, Rust, Java, C++, C, C#
- Wave 1 features only (zero-cost extraction from git log --numstat)
- All analysis code in `run_evidence_analysis.py` (21 analysis steps, 23 figures)
- Results in `data/large_scale/evidence/`
- Figures in `paper/figures/fig_evidence_*.pdf` (23 PDFs)
- Paper in `paper/paper_v2.tex` (11+ pages, 21 findings)
