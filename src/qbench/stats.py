"""Statistics (SPEC.md §10): bootstrap CIs, non-parametric tests, effect sizes, Holm.

Bootstrap: percentile intervals with 10,000 resamples by default. Percentile was
chosen over BCa because BCa's jackknife acceleration is unstable for the very
small samples here (n = number of sessions, about 5).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as st
from statsmodels.stats.multitest import multipletests

N_BOOT = 10_000


@dataclass(frozen=True)
class CI:
    """Point estimate with a confidence interval."""

    estimate: float
    low: float
    high: float
    n: int


@dataclass(frozen=True)
class TestResult:
    """A test statistic, p-value, effect size and sample size."""

    name: str
    statistic: float
    p_value: float
    effect_size: float
    effect_name: str
    n: int


def bootstrap_ci(values: Sequence[float], seed: int, stat: Callable = np.mean,
                 n_boot: int = N_BOOT, level: float = 0.95) -> CI:
    """Percentile bootstrap CI of `stat` over `values` (seeded)."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("no values")
    est = float(stat(x))
    if x.size == 1:
        return CI(est, float("nan"), float("nan"), 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = np.apply_along_axis(stat, 1, x[idx])
    alpha = (1 - level) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    return CI(est, float(lo), float(hi), int(x.size))


def coefficient_of_variation(values: Sequence[float]) -> float:
    """Sample standard deviation (ddof=1) divided by the mean."""
    x = np.asarray(values, dtype=float)
    return float(np.std(x, ddof=1) / np.mean(x))


def kruskal_wallis(groups: Sequence[Sequence[float]]) -> TestResult:
    """Kruskal-Wallis H test; effect size epsilon^2 = H / (n - 1)."""
    h, p = st.kruskal(*groups)
    n = sum(len(g) for g in groups)
    return TestResult("kruskal_wallis", float(h), float(p), float(h / (n - 1)),
                      "epsilon_squared", n)


def friedman(blocks: np.ndarray) -> TestResult:
    """Friedman test on a (blocks x treatments) array; effect size Kendall's W."""
    blocks = np.asarray(blocks, dtype=float)
    n, k = blocks.shape
    chi2, p = st.friedmanchisquare(*blocks.T)
    return TestResult("friedman", float(chi2), float(p), float(chi2 / (n * (k - 1))),
                      "kendalls_w", n)


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> TestResult:
    """Paired Wilcoxon signed-rank test; effect size matched-pairs rank-biserial r.

    r = (W+ - W-) / (W+ + W-), zero differences dropped (Wilcoxon's convention).
    """
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return TestResult("wilcoxon", 0.0, 1.0, 0.0, "rank_biserial", 0)
    ranks = st.rankdata(np.abs(d))
    w_plus, w_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    stat, p = st.wilcoxon(d)
    return TestResult("wilcoxon", float(stat), float(p),
                      float((w_plus - w_minus) / (w_plus + w_minus)), "rank_biserial", int(d.size))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values."""
    return [float(p) for p in multipletests(list(p_values), method="holm")[1]]


def spearman(x: Sequence[float], y: Sequence[float]) -> TestResult:
    """Spearman rank correlation (rho is its own effect size)."""
    rho, p = st.spearmanr(x, y)
    return TestResult("spearman", float(rho), float(p), float(rho), "rho", len(x))
