"""Simplified training: direct-only + Chebyshev uniform (2026-12-24).

Li's idea: drop the four-mechanism stack; train only on his original
direct form Y=f(X)+h(Z)+eps with Chebyshev-basis uniform-coefficient
edges. Coverage from Chebyshev uniform, structure kept minimal.

Single variable: mechanism all -> direct, edge sampling fixed
cheb-uniform. Arms:
- cheb-uniform-all (rerun, same seeds as zeroshot wild)
- cheb-uniform-direct
- monomial-taylor-all (baseline rerun)
Tests: same wild families, same seeds as exp_zeroshot_wild.py
(analytic 3000+seed, wild 5000+seed), all-mechanism test data.
Confounder group is the key criterion.

Outputs: direct_cheb_results.json, DIRECT_CHEB_REPORT.md
"""
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, fname):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wild = load("wild", "exp_zeroshot_wild.py")
cheb = wild.cheb
ideal = wild.ideal
rig = wild.rig
SEEDS = [0, 1, 2, 3, 4]

ARMS = [("cheb-uniform-all", "cheb-uniform", "all"),
        ("cheb-uniform-direct", "cheb-uniform", "direct"),
        ("monomial-taylor-all", "monomial-taylor", "all")]


def main():
    results = {}
    for seed in SEEDS:
        tests = {}
        r = np.random.default_rng(3000 + seed)
        tests["analytic"] = ideal.gen_batch(
            r, "all", ideal.analytic_edge, rig.TEST_PER_CLASS)
        for fam in ["nonsmooth", "slowdecay", "highfreq"]:
            r = np.random.default_rng(5000 + seed)
            edge = lambda rng, fam=fam: wild.wild_edge(rng, fam)
            tests[fam] = ideal.gen_batch(
                r, "all", edge, rig.TEST_PER_CLASS)
        for name, scheme, mech in ARMS:
            r = np.random.default_rng(4000 + seed)
            edge = lambda rng, scheme=scheme: cheb.draw_edge(rng, scheme)
            dtr, ytr = ideal.gen_batch(r, mech, edge,
                                       rig.TRAIN_PER_CLASS,
                                       root_dist="random")
            ideal.run_arm(results, name, dtr, ytr, "rich", tests, seed)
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
    with open(os.path.join(HERE, "direct_cheb_results.json"), "w") as fh:
        json.dump({"seeds": SEEDS, "summary": summary}, fh, indent=2)

    def cell(key):
        s = summary[key]
        return (f"{s['overall']['mean']*100:.1f}±{s['overall']['sd']*100:.1f} "
                f"(confounder {s['confounder']['mean']*100:.1f}±"
                f"{s['confounder']['sd']*100:.1f} / chain "
                f"{s['chain']['mean']*100:.1f} / collider "
                f"{s['collider']['mean']*100:.1f})")

    test_names = ["analytic", "nonsmooth", "slowdecay", "highfreq"]
    lines = ['# Simplified training: direct form + Chebyshev uniform (2026-12-24)\n',
             'Idea: drop the four-mechanism stack, train only on the direct form Y=f(X)+h(Z)+e with Chebyshev-basis uniform-coefficient edges. Single variable: mechanism all to direct, edge sampling fixed. Same wild-family tests, 5 seeds, confounder first.\n',
             "| Training | " + " | ".join(test_names) + " |",
             "|---|" + "---|" * len(test_names)]
    for name, _, _ in ARMS:
        lines.append(f"| {name} | " + " | ".join(
            cell(f"{name}->{t}") for t in test_names) + " |")
    lines.append("\nRaw numbers: direct_cheb_results.json. Code: exp_direct_cheb.py.")
    with open(os.path.join(HERE, "DIRECT_CHEB_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("written: direct_cheb_results.json, DIRECT_CHEB_REPORT.md")


if __name__ == "__main__":
    main()
