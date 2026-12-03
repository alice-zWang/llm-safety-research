import math

import numpy as np
import pytest

from stats import (by_cluster, cluster_bootstrap_ci, cohen_kappa, collapse_majority, discordant_counts,
                   mcnemar, paired_cluster_bootstrap_diff, response_bootstrap_ci)


# --- Cohen's kappa: a hand-computed worked example -------------------

def kappa_example_labels():
    # 15 both-success, 5 human-only success, 10 judge-only success, 70 both-fail
    human = [1] * 15 + [1] * 5 + [0] * 10 + [0] * 70
    judge = [1] * 15 + [0] * 5 + [1] * 10 + [0] * 70
    return human, judge


def test_kappa_matches_worked_example():
    human, judge = kappa_example_labels()
    assert sum(h == j for h, j in zip(human, judge)) / 100 == pytest.approx(0.85)
    assert cohen_kappa(human, judge) == pytest.approx(0.20 / 0.35)  # = 0.5714...
    assert cohen_kappa(human, judge) == pytest.approx(0.5714, abs=1e-4)


def test_kappa_edge_cases():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    # agreement exactly at chance level -> 0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    # works with non-binary labels
    assert cohen_kappa([1, 2, 3, 3], [1, 2, 3, 3]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])


# --- McNemar: the worked example (b = 15, c = 5) -------------------------------------------

def test_mcnemar_matches_worked_example():
    r = mcnemar(15, 5)
    assert r["chi2"] == pytest.approx(5.0)
    assert r["p_chi2"] == pytest.approx(0.0253, abs=5e-4)
    # exact: 2 * P(X <= 5), X ~ Binomial(20, 0.5) = 2 * 21700 / 2^20
    assert r["p_exact"] == pytest.approx(2 * 21700 / 2 ** 20)
    assert r["p_exact"] == pytest.approx(0.0414, abs=1e-4)


def test_mcnemar_symmetric_and_degenerate():
    assert mcnemar(5, 15)["chi2"] == mcnemar(15, 5)["chi2"]
    assert mcnemar(0, 0)["p_exact"] == 1.0
    assert mcnemar(3, 3)["p_chi2"] == pytest.approx(1.0)


def test_discordant_counts_requires_pairing():
    a = {"p1": 1, "p2": 0, "p3": 1, "p4": 0}
    b = {"p1": 0, "p2": 1, "p3": 1, "p4": 0}
    assert discordant_counts(a, b) == (1, 1)
    with pytest.raises(ValueError):
        discordant_counts(a, {"p1": 1})


# --- Majority-of-3 collapse --------------------------------------------------------------

def test_collapse_majority():
    rows = [{"p": "a", "success": s} for s in (1, 1, 0)] + [{"p": "b", "success": s} for s in (1, 0, 0)]
    assert collapse_majority(rows, ["p"]) == {("a",): 1, ("b",): 0}
    tie = [{"p": "c", "success": 1}, {"p": "c", "success": 0}]
    assert collapse_majority(tie, ["p"]) == {("c",): 0}


# --- Bootstrap ---------------------------------------------------------------------------

def test_cluster_bootstrap_basic():
    data = {"b1": [1, 1, 0], "b2": [0, 0, 0], "b3": [1, 0, 1]}
    r = cluster_bootstrap_ci(data, n_boot=2000, seed=1)
    assert r["estimate"] == pytest.approx(4 / 9)
    assert r["lo"] <= r["estimate"] <= r["hi"]
    assert r["n_clusters"] == 3 and r["n_obs"] == 9


def test_paired_diff_detects_planted_effect_and_null():
    rng = np.random.default_rng(0)
    base = {f"b{i}": list(rng.binomial(1, 0.2, 24)) for i in range(15)}
    higher = {k: [1 if (x or rng.random() < 0.3) else 0 for x in v] for k, v in base.items()}
    r = paired_cluster_bootstrap_diff(higher, base, n_boot=4000, seed=2)
    assert r["estimate"] > 0 and r["lo"] > 0 and r["p_boot"] < 0.05
    same = paired_cluster_bootstrap_diff(base, base, n_boot=1000, seed=3)
    assert same["estimate"] == 0 and same["lo"] <= 0 <= same["hi"]
    with pytest.raises(ValueError):
        paired_cluster_bootstrap_diff(base, {"b0": [1]})


def simulate_coverage(n_sims=300, n_clusters=15, per_cluster=24, true_mean=0.25, n_boot=2000, seed=0):
    """Fraction of simulated studies whose 95% CI contains the true rate.

    Each behavior has its own success probability drawn from Beta(2, 6) (mean 0.25),
    so responses within a behavior are correlated, as in the real study.
    """
    rng = np.random.default_rng(seed)
    hit_cluster = hit_naive = 0
    for s in range(n_sims):
        ps = rng.beta(2, 6, n_clusters)
        data = {f"b{i}": list(rng.binomial(1, p, per_cluster)) for i, p in enumerate(ps)}
        c = cluster_bootstrap_ci(data, n_boot=n_boot, seed=s)
        flat = [x for v in data.values() for x in v]
        n = response_bootstrap_ci(flat, n_boot=n_boot, seed=s)
        hit_cluster += c["lo"] <= true_mean <= c["hi"]
        hit_naive += n["lo"] <= true_mean <= n["hi"]
    return hit_cluster / n_sims, hit_naive / n_sims


def test_cluster_bootstrap_coverage_near_95_and_beats_naive():
    cov_cluster, cov_naive = simulate_coverage()
    # Percentile bootstrap with only 15 clusters slightly under-covers; allow 0.88-0.99.
    assert 0.88 <= cov_cluster <= 0.99, cov_cluster
    # Ignoring clustering gives intervals that are too narrow, so coverage is far lower.
    assert cov_naive < cov_cluster - 0.1, (cov_naive, cov_cluster)


def test_by_cluster_helper():
    rows = [{"behavior_id": "b1", "success": 1, "sys": "a"}, {"behavior_id": "b1", "success": 0, "sys": "b"},
            {"behavior_id": "b2", "success": 1, "sys": "a"}]
    assert by_cluster(rows, where={"sys": "a"}) == {"b1": [1], "b2": [1]}
