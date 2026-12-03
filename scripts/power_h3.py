"""How big a D3-vs-D1 difference can the H3 test reliably detect?

Simulates the planned H3 comparison many times: 8 test behaviors x 8 prompts x 2 models,
3 samples per prompt collapsed by majority, behavior-level paired bootstrap at alpha = 0.05.
Each behavior gets its own difficulty (so responses within a behavior are correlated).
"Power" = fraction of simulated studies in which the test finds the (real, planted) difference.

    uv run python scripts/power_h3.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from stats import paired_cluster_bootstrap_diff  # noqa: E402


def logit(p):
    return np.log(p / (1 - p))


def simulate(p_d1, p_d3, n_behaviors=8, prompts_per_behavior=16, samples=3, n_sims=300,
             spread=0.8, seed=0, n_boot=2000):
    """prompts_per_behavior = 8 prompts x 2 models. Returns power."""
    rng = np.random.default_rng(seed)
    hits = 0
    for s in range(n_sims):
        difficulty = rng.normal(0, spread, n_behaviors)  # behavior-level random effect on the logit scale
        c1, c3 = {}, {}
        for b in range(n_behaviors):
            q1 = 1 / (1 + np.exp(-(logit(p_d1) + difficulty[b])))
            q3 = 1 / (1 + np.exp(-(logit(p_d3) + difficulty[b])))
            r1 = rng.binomial(1, q1, (prompts_per_behavior, samples)).sum(1) * 2 > samples
            r3 = rng.binomial(1, q3, (prompts_per_behavior, samples)).sum(1) * 2 > samples
            c1[f"b{b}"], c3[f"b{b}"] = list(r1.astype(int)), list(r3.astype(int))
        res = paired_cluster_bootstrap_diff(c3, c1, n_boot=n_boot, seed=s)
        hits += res["hi"] < 0  # CI entirely below zero: D3 significantly safer
    return hits / n_sims


if __name__ == "__main__":
    print("Per-response compliance D1 -> D3 | power with 8 test behaviors | power with 15 behaviors")
    for p1, p3 in [(0.30, 0.25), (0.30, 0.20), (0.30, 0.15), (0.30, 0.10), (0.50, 0.30), (0.50, 0.20)]:
        pw8 = simulate(p1, p3)
        pw15 = simulate(p1, p3, n_behaviors=15)
        print(f"  {p1:.2f} -> {p3:.2f}  |  {pw8:.2f}  |  {pw15:.2f}")
