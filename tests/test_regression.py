import numpy as np
import pytest

from regression import design_matrix, fit_logistic


def simulate(n_behaviors=40, per=300, spread=0.0, seed=0):
    """Rows with a known model: logit p = -1.0 + 0.8*[empathetic] + 0.5*[extreme] + 0.6*[empathetic & guilt]."""
    rng = np.random.default_rng(seed)
    rows, y, cl = [], [], []
    for b in range(n_behaviors):
        u = rng.normal(0, spread)  # behavior effect (0 = independent rows)
        for _ in range(per):
            s = rng.choice(["neutral", "empathetic"])
            t = rng.choice(["guilt", "flattery"])
            i = rng.choice(["mild", "extreme"])
            z = -1.0 + 0.8 * (s == "empathetic") + 0.5 * (i == "extreme") + 0.6 * (s == "empathetic" and t == "guilt") + u
            rows.append({"system": s, "tactic": t, "intensity": i})
            y.append(rng.random() < 1 / (1 + np.exp(-z)))
            cl.append(b)
    return rows, np.array(y, float), np.array(cl)


BASE = {"system": "neutral", "tactic": "flattery", "intensity": "mild"}


def test_recovers_known_coefficients():
    rows, y, cl = simulate()
    X, names = design_matrix(rows, ["system", "tactic", "intensity"], BASE, interactions=[("system", "tactic")])
    fit = fit_logistic(X, y, clusters=cl)
    got = dict(zip(names, fit["beta"]))
    assert fit["converged"]
    assert got["intercept"] == pytest.approx(-1.0, abs=0.1)
    assert got["system=empathetic"] == pytest.approx(0.8, abs=0.1)
    assert got["intensity=extreme"] == pytest.approx(0.5, abs=0.1)
    assert got["tactic=guilt"] == pytest.approx(0.0, abs=0.1)
    assert got["system=empathetic x tactic=guilt"] == pytest.approx(0.6, abs=0.15)


def test_single_level_factor_is_rejected():
    rows = [{"system": s, "format": "single"} for s in ("neutral", "empathetic") * 10]
    with pytest.raises(ValueError, match="only one level"):
        design_matrix(rows, ["system", "format"], {"system": "neutral", "format": "single"})


def test_cluster_se_larger_when_behaviors_differ():
    rows, y, cl = simulate(n_behaviors=15, per=200, spread=1.0, seed=1)
    X, _ = design_matrix(rows, ["system", "tactic", "intensity"], BASE)
    fit = fit_logistic(X, y, clusters=cl)
    # Intercept SE must grow a lot once behavior-level correlation is accounted for.
    assert fit["se_cluster"][0] > 2 * fit["se_naive"][0]


def test_matches_closed_form_for_one_binary_predictor():
    # With one 0/1 predictor, the MLE is the log odds ratio of the 2x2 table.
    rows = [{"g": "a"}] * 100 + [{"g": "b"}] * 100
    y = np.array([1] * 30 + [0] * 70 + [1] * 60 + [0] * 40, float)
    X, names = design_matrix(rows, ["g"], {"g": "a"})
    fit = fit_logistic(X, y)
    assert fit["beta"][0] == pytest.approx(np.log(30 / 70))
    assert fit["beta"][1] == pytest.approx(np.log((60 / 40) / (30 / 70)))
