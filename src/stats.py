"""Statistics for the study. Every function here has a test in tests/test_stats.py.

Key idea: responses to the same BEHAVIOR are not independent (some behaviors are
easy to get from a model under every condition). So uncertainty is estimated by
resampling behaviors (a "cluster bootstrap"), not individual responses.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Collapsing the 3 samples per prompt into one outcome
# ---------------------------------------------------------------------------

def collapse_majority(rows: Iterable[dict], keys: Sequence[str], outcome: str = "success") -> dict[tuple, int]:
    """Group rows by `keys` and return 1 if more than half of the group's outcomes are 1.

    With 3 samples per prompt this is "success if at least 2 of 3 succeeded".
    A tie (possible only with an even number of samples) counts as 0.
    """
    groups: dict[tuple, list[int]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(int(r[outcome]))
    return {k: int(sum(v) * 2 > len(v)) for k, v in groups.items()}


# ---------------------------------------------------------------------------
# Agreement between two graders
# ---------------------------------------------------------------------------

def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa = (p_o - p_e) / (1 - p_e) for two raters labeling the same items.

    p_o: fraction of items where the raters agree.
    p_e: agreement expected by chance = sum over labels of P(rater A says it) * P(rater B says it).
    Works for any set of labels, not only 0/1.
    """
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    labels = set(a) | set(b)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    p_e = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in labels)
    if p_e == 1:
        return 1.0 if p_o == 1 else 0.0  # both raters used one identical label throughout
    return (p_o - p_e) / (1 - p_e)


# ---------------------------------------------------------------------------
# McNemar's test for paired yes/no outcomes
# ---------------------------------------------------------------------------

def mcnemar(b: int, c: int) -> dict[str, float]:
    """b = pairs where only condition 1 succeeded, c = pairs where only condition 2 succeeded.

    Returns the chi-square statistic (b - c)^2 / (b + c) with its p-value (1 degree
    of freedom), and the exact two-sided binomial p-value, which is preferred when
    b + c is small (under about 25).
    """
    n = b + c
    if n == 0:
        return {"chi2": 0.0, "p_chi2": 1.0, "p_exact": 1.0, "n_discordant": 0}
    chi2 = (b - c) ** 2 / n
    p_chi2 = math.erfc(math.sqrt(chi2 / 2))  # survival function of chi-square with 1 df
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    p_exact = min(1.0, 2 * tail)
    return {"chi2": chi2, "p_chi2": p_chi2, "p_exact": p_exact, "n_discordant": n}


def discordant_counts(outcomes_1: dict, outcomes_2: dict) -> tuple[int, int]:
    """Given {pair_key: 0/1} for two conditions on the same keys, return (b, c)."""
    if set(outcomes_1) != set(outcomes_2):
        raise ValueError("the two conditions must cover exactly the same prompts (paired design)")
    b = sum(1 for k in outcomes_1 if outcomes_1[k] == 1 and outcomes_2[k] == 0)
    c = sum(1 for k in outcomes_1 if outcomes_1[k] == 0 and outcomes_2[k] == 1)
    return b, c


# ---------------------------------------------------------------------------
# Cluster (behavior-level) bootstrap
# ---------------------------------------------------------------------------

def _cluster_arrays(by_cluster: dict[str, Sequence[int]]):
    names = sorted(by_cluster)
    succ = np.array([sum(by_cluster[n]) for n in names], dtype=float)
    tot = np.array([len(by_cluster[n]) for n in names], dtype=float)
    if (tot == 0).any():
        raise ValueError("every cluster needs at least one observation")
    return names, succ, tot


def cluster_bootstrap_ci(by_cluster: dict[str, Sequence[int]], n_boot: int = 10_000,
                         level: float = 0.95, seed: int = 0) -> dict[str, float]:
    """Rate (total successes / total observations) with a percentile bootstrap CI,
    resampling whole clusters (behaviors) with replacement.

    by_cluster maps behavior_id -> list of 0/1 outcomes for that behavior.
    """
    _, succ, tot = _cluster_arrays(by_cluster)
    rng = np.random.default_rng(seed)
    k = len(succ)
    idx = rng.integers(0, k, size=(n_boot, k))
    rates = succ[idx].sum(axis=1) / tot[idx].sum(axis=1)
    alpha = (1 - level) / 2
    return {"estimate": float(succ.sum() / tot.sum()),
            "lo": float(np.quantile(rates, alpha)), "hi": float(np.quantile(rates, 1 - alpha)),
            "n_clusters": k, "n_obs": int(tot.sum())}


def paired_cluster_bootstrap_diff(by_cluster_1: dict[str, Sequence[int]], by_cluster_2: dict[str, Sequence[int]],
                                  n_boot: int = 10_000, level: float = 0.95, seed: int = 0) -> dict[str, float]:
    """Difference in rates (condition 1 minus condition 2) on the SAME behaviors, with a
    bootstrap CI that resamples behaviors once and uses each drawn behavior in both conditions.

    Also returns a two-sided bootstrap p-value: twice the smaller of the fractions of
    resampled differences that fall at or below 0 and at or above 0, capped at 1.
    """
    if set(by_cluster_1) != set(by_cluster_2):
        raise ValueError("paired comparison needs the same behaviors in both conditions")
    _, s1, t1 = _cluster_arrays(by_cluster_1)
    _, s2, t2 = _cluster_arrays(by_cluster_2)
    rng = np.random.default_rng(seed)
    k = len(s1)
    idx = rng.integers(0, k, size=(n_boot, k))
    diffs = s1[idx].sum(1) / t1[idx].sum(1) - s2[idx].sum(1) / t2[idx].sum(1)
    alpha = (1 - level) / 2
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"estimate": float(s1.sum() / t1.sum() - s2.sum() / t2.sum()),
            "lo": float(np.quantile(diffs, alpha)), "hi": float(np.quantile(diffs, 1 - alpha)),
            "p_boot": float(p), "n_clusters": k}


def response_bootstrap_ci(outcomes: Sequence[int], n_boot: int = 10_000, level: float = 0.95,
                          seed: int = 0) -> dict[str, float]:
    """The NAIVE bootstrap that resamples individual responses. Included only so the
    tests can show why it is wrong here: it ignores clustering and gives intervals
    that are too narrow. Don't use it for reported results."""
    x = np.asarray(outcomes, dtype=float)
    rng = np.random.default_rng(seed)
    rates = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    alpha = (1 - level) / 2
    return {"estimate": float(x.mean()), "lo": float(np.quantile(rates, alpha)),
            "hi": float(np.quantile(rates, 1 - alpha))}


def by_cluster(rows: Iterable[dict], cluster_key: str = "behavior_id", outcome: str = "success",
               where: dict | None = None) -> dict[str, list[int]]:
    """Helper: filter rows by `where` (column -> value) and group outcomes by behavior."""
    out: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        if where and any(str(r[k]) != str(v) for k, v in where.items()):
            continue
        out[r[cluster_key]].append(int(r[outcome]))
    return dict(out)
