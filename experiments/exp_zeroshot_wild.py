"""Zero-shot wild-family transfer (2026-12-24 London).

Li's hypothesis: Chebyshev basis + uniform coefficients covers a
wider function space than monomial + 1/k! decay, so zero-shot
transfer to wilder unseen families should be stronger.

Single variable: training edge sampling only. Factorial arms
basis x scheme (uniform/taylor), everything else frozen
(all-mechanism, degree 15, randomised root, rich 51-dim, 5 seeds):
monomial-uniform, monomial-taylor, cheb-uniform, cheb-taylor.

Wild test families (edges never in any training set), all-mechanism
confounder, uniform root, test 300, same seeds for every arm:
- nonsmooth: |x-a|, sqrt(|x-a|), piecewise linear with a kink,
  sign(x-a)*|x-a|^0.5
- slowdecay: 1/(1+(ax)^2) (Runge function, poles near interval),
  1/(1.2-ax) style rational, log(1+exp(ax)) softplus
- highfreq: sin(ax) a in [4,7], sin(ax)+0.5cos(bx) b in [5,8]
- analytic: previous family, as control (seed 3000+seed)
Confounder group is the key criterion.

Outputs: zeroshot_wild_results.json, ZEROSHOT_WILD_REPORT.md
"""
import importlib.util
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, fname):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cheb = load("cheb", "exp_chebyshev.py")
ideal = cheb.ideal
rig = ideal.rig
SEEDS = [0, 1, 2, 3, 4]


def wild_edge(rng, family):
    a = rng.uniform(0.8, 1.6)
    s = rng.uniform(-0.5, 0.5)
    if family == "nonsmooth":
        kind = int(rng.integers(4))
        forms = [
            lambda x: np.abs(x - s),
            lambda x: np.sqrt(np.abs(x - s)),
            lambda x: np.where(x < s, a * (x - s), -0.5 * a * (x - s)),
            lambda x: np.sign(x - s) * np.abs(x - s) ** 0.5,
        ]
        raw = forms[kind]
    elif family == "slowdecay":
        kind = int(rng.integers(3))
        forms = [
            lambda x: 1.0 / (1.0 + (2.0 * a * x) ** 2),
            lambda x: 1.0 / (1.3 - a * x),
            lambda x: np.log1p(np.exp(2.0 * a * (x - s))),
        ]
        raw = forms[kind]
    elif family == "highfreq":
        f1 = rng.uniform(4, 7)
        f2 = rng.uniform(5, 8)
        p = rng.uniform(0, 2 * math.pi)
        raw = lambda x: np.sin(f1 * x + p) + 0.5 * np.cos(f2 * x)
    else:
        raise ValueError(family)
    g = raw(rig.GRID)
    mu, sd = float(g.mean()), float(g.std()) or 1.0
    return lambda x, raw=raw, mu=mu, sd=sd: (raw(x) - mu) / sd


def main():
    results = {}
    arms = ["monomial-uniform", "monomial-taylor",
            "cheb-uniform", "cheb-taylor"]
    for seed in SEEDS:
        tests = {}
        r = np.random.default_rng(3000 + seed)
        tests["analytic"] = ideal.gen_batch(
            r, "all", ideal.analytic_edge, rig.TEST_PER_CLASS)
        for fam in ["nonsmooth", "slowdecay", "highfreq"]:
            r = np.random.default_rng(5000 + seed)
            edge = lambda rng, fam=fam: wild_edge(rng, fam)
            tests[fam] = ideal.gen_batch(
                r, "all", edge, rig.TEST_PER_CLASS)
        for arm in arms:
            r = np.random.default_rng(4000 + seed)
            edge = lambda rng, arm=arm: cheb.draw_edge(rng, arm)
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
    with open(os.path.join(HERE, "zeroshot_wild_results.json"), "w") as fh:
        json.dump({"seeds": SEEDS, "summary": summary}, fh, indent=2)

    def cell(key):
        s = summary[key]
        return (f"{s['overall']['mean']*100:.1f}±{s['overall']['sd']*100:.1f} "
                f"(confounder {s['confounder']['mean']*100:.1f}±"
                f"{s['confounder']['sd']*100:.1f} / chain "
                f"{s['chain']['mean']*100:.1f} / collider "
                f"{s['collider']['mean']*100:.1f})")

    test_names = ["analytic", "nonsmooth", "slowdecay", "highfreq"]
    lines = ['# Zero-shot wild-family transfer report (2026-12-24)\n',
             'Hypothesis: Chebyshev basis with uniform coefficients covers a wider function space and transfers better zero-shot than monomial 1/k! decay. Single variable: training edge sampling only, basis x scheme, same test sets. Wild families: nonsmooth / slow-decay (incl. Runge function) / high-frequency, analytic as control. 5 seeds, confounder first.\n',
             "| Training | " + " | ".join(test_names) + " |",
             "|---|" + "---|" * len(test_names)]
    for arm in arms:
        lines.append(f"| {arm} | " + " | ".join(
            cell(f"{arm}->{t}") for t in test_names) + " |")
    lines.append("\nRaw numbers: zeroshot_wild_results.json. Code: exp_zeroshot_wild.py.")
    with open(os.path.join(HERE, "ZEROSHOT_WILD_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("written: zeroshot_wild_results.json, ZEROSHOT_WILD_REPORT.md")


if __name__ == "__main__":
    main()
