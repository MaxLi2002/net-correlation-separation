"""Chebyshev basis edge sampling (2026-12-24 London).

Question (Li): monomial uniform coefficients collapse at degree 15
(Runge-type endpoint dominance). Does a Chebyshev basis fix it,
even with uniform coefficients?

Full factorial, basis x coefficient scheme, one factor at a time
(all-mechanism confounder, degree 15, randomised root, rich 51-dim
features, train 600, judge 30 tanh, pure CrossEntropy, 5 seeds):
- monomial-uniform / monomial-taylor / monomial-geo
- cheb-uniform / cheb-taylor / cheb-geo
  (Bernstein: analytic functions have geometric Chebyshev decay)
monomial-taylor is the combo baseline rerun.

Edges standardised to unit variance on rig.GRID, same as before.
Tests identical to combo experiment: analytic-all-clean (seed
3000+seed), analytic-all-gaussroot (3200+seed), analytic-pure-clean
(3000+seed). Confounder group is the key criterion.

Outputs: chebyshev_results.json, CHEBYSHEV_REPORT.md
"""
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "ideal", os.path.join(HERE, "exp_ideal_checks.py"))
ideal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ideal)
rig = ideal.rig
SEEDS = [0, 1, 2, 3, 4]
DEGREE = ideal.DEGREE
POW = ideal.POW


def cheb_basis(x):
    """T_0..T_DEGREE at points x (clipped to [-1,1] for arccos)."""
    theta = np.arccos(np.clip(x, -1.0, 1.0))
    return np.cos(np.outer(theta, POW))


def draw_edge(rng, arm):
    basis, scheme = arm.split("-")
    c = rng.uniform(-1, 1, DEGREE + 1)
    if scheme == "taylor":
        c = c / ideal.FACT
    elif scheme == "geo":
        c = c * rng.uniform(1.5, 3.0) ** (-POW)
    elif scheme != "uniform":
        raise ValueError(arm)
    if basis == "monomial":
        raw = lambda x, c=c: sum(c[k] * x**k for k in range(len(c)))
    elif basis == "cheb":
        raw = lambda x, c=c: cheb_basis(np.asarray(x, dtype=float)) @ c
    else:
        raise ValueError(arm)
    g = raw(rig.GRID)
    mu, sd = float(g.mean()), float(g.std()) or 1.0
    return lambda x, raw=raw, mu=mu, sd=sd: (raw(x) - mu) / sd


def main():
    results = {}
    arms = ["monomial-uniform", "monomial-taylor", "monomial-geo",
            "cheb-uniform", "cheb-taylor", "cheb-geo"]
    for seed in SEEDS:
        tests = {}
        r = np.random.default_rng(3000 + seed)
        tests["analytic-all-clean"] = ideal.gen_batch(
            r, "all", ideal.analytic_edge, rig.TEST_PER_CLASS)
        r = np.random.default_rng(3200 + seed)
        tests["analytic-all-gaussroot"] = ideal.gen_batch(
            r, "all", ideal.analytic_edge, rig.TEST_PER_CLASS,
            root_dist="gauss")
        r = np.random.default_rng(3000 + seed)
        tests["analytic-pure-clean"] = ideal.gen_batch(
            r, "pure", ideal.analytic_edge, rig.TEST_PER_CLASS)

        for arm in arms:
            r = np.random.default_rng(4000 + seed)
            edge = lambda rng, arm=arm: draw_edge(rng, arm)
            dtr, ytr = ideal.gen_batch(r, "all", edge,
                                       rig.TRAIN_PER_CLASS,
                                       root_dist="random")
            ideal.run_arm(results, arm, dtr, ytr, "rich", tests, seed)
        print(f"seed {seed} done", flush=True)

    def agg(runs):
        out = {}
        for k in ["overall"] + rig.CLASS_NAMES:
            vals = np.array([r[k] for r in runs])
            out[k] = {"mean": float(vals.mean()),
                      "sd": float(vals.std(ddof=1)),
                      "per_seed": [float(v) for v in vals]}
        return out

    summary = {k: agg(v) for k, v in results.items()}
    with open(os.path.join(HERE, "chebyshev_results.json"), "w") as fh:
        json.dump({"seeds": SEEDS, "summary": summary}, fh, indent=2)

    def cell(key):
        s = summary[key]
        return (f"{s['overall']['mean']*100:.1f}±{s['overall']['sd']*100:.1f} "
                f"(confounder {s['confounder']['mean']*100:.1f}±"
                f"{s['confounder']['sd']*100:.1f} / chain "
                f"{s['chain']['mean']*100:.1f} / collider "
                f"{s['collider']['mean']*100:.1f})")

    test_names = ["analytic-all-clean", "analytic-all-gaussroot",
                  "analytic-pure-clean"]
    lines = ['# Chebyshev basis edge sampling report (2026-12-24)\n',
             'Question: monomial uniform coefficients collapse at degree 15 (Runge-type endpoint dominance). Does a Chebyshev basis fix transfer with uniform coefficients? Basis x scheme full factorial, one factor at a time, rest frozen (all mechanisms, randomised root, rich 51-dim, 5 seeds, confounder first).\n',
             "| Training | " + " | ".join(test_names) + " |",
             "|---|" + "---|" * len(test_names)]
    for arm in arms:
        lines.append(f"| {arm} | " + " | ".join(
            cell(f"{arm}->{t}") for t in test_names) + " |")
    lines.append("\nRaw numbers: chebyshev_results.json. Code: exp_chebyshev.py.")
    with open(os.path.join(HERE, "CHEBYSHEV_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("written: chebyshev_results.json, CHEBYSHEV_REPORT.md")


if __name__ == "__main__":
    main()
