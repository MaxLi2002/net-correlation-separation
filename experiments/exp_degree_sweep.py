"""Polynomial-degree sweep for the FNN judge (2026-12-23).

Question: does increasing the degree of the polynomial training family
(poly4 -> poly6 -> poly8 -> poly10 -> poly13) improve transfer to unseen
function families (simple_trig / complex_trig / analytic)?

Two coefficient schemes per degree:
- uniform: c_k ~ U(-1, 1) for all k (same scheme as the 2026-12-16 run).
- taylor:  c_k ~ U(-1, 1) / k!  (Taylor-magnitude decay, as in the
  framework note: degree 13 with Taylor-scale coefficients).

Everything else matches exp_rigorous_2026-12-16.py: pure confounder
Z->X, Z->Y (no direct X->Y), chain X->Y->Z, collider X->Z<-Y;
n=500, noise sigma=0.3, root U(-1,1), edge functions standardised to
unit variance on grid [-2,2], amplitude U(0.7,1.3); train 600
(200/class), test 300 (100/class), 5 seeds; enhanced features;
judge input->30 tanh->3, Adam lr=0.01, 600 epochs, pure CrossEntropy
(no PINN/KPC loss term in this script).

Outputs: degree_sweep_results.json, DEGREE_SWEEP_REPORT.md
"""
import importlib.util
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "rigorous", os.path.join(HERE, "exp_rigorous_2026-12-16.py"))
rig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rig)

DEGREES = [4, 6, 8, 10, 13]
SCHEMES = ["uniform", "taylor"]
TEST_FAMILIES = ["simple_trig", "complex_trig", "analytic"]
SEEDS = [0, 1, 2, 3, 4]


def draw_poly(rng, degree, scheme):
    """Polynomial sum_{k=0..degree} c_k x^k, standardised on rig.GRID."""
    c = rng.uniform(-1, 1, degree + 1)
    if scheme == "taylor":
        c = c / np.array([math.factorial(k) for k in range(degree + 1)],
                         dtype=float)
    raw = lambda x, c=c: sum(c[k] * x**k for k in range(len(c)))
    g = raw(rig.GRID)
    mu, sd = float(g.mean()), float(g.std())
    if sd < 1e-8:
        sd = 1.0
    return lambda x, raw=raw, mu=mu, sd=sd: (raw(x) - mu) / sd


def gen_dataset_poly(rng, structure, degree, scheme):
    """Same structures as rig.gen_dataset, polynomial edges of given degree."""
    n = rig.N_SAMPLES
    f1 = draw_poly(rng, degree, scheme)
    f2 = draw_poly(rng, degree, scheme)
    a1 = rng.uniform(0.7, 1.3)
    a2 = rng.uniform(0.7, 1.3)
    eps = lambda: rig.NOISE * rng.standard_normal(n)
    if structure == 0:  # pure confounder Z->X, Z->Y, no direct X->Y
        Z = rng.uniform(-1, 1, n)
        X = a1 * f1(Z) + eps()
        Y = a2 * f2(Z) + eps()
    elif structure == 1:  # chain X->Y->Z
        X = rng.uniform(-1, 1, n)
        Y = a1 * f1(X) + eps()
        Z = a2 * f2(np.clip(Y, -2, 2)) + eps()
    else:  # collider X->Z<-Y
        X = rng.uniform(-1, 1, n)
        Y = rng.uniform(-1, 1, n)
        Z = a1 * f1(X) + a2 * f2(Y) + eps()
    return np.column_stack([X, Y, Z])


def gen_batch_poly(rng, degree, scheme, per_class):
    data, labels = [], []
    for s in range(3):
        for _ in range(per_class):
            data.append(gen_dataset_poly(rng, s, degree, scheme))
            labels.append(s)
    return np.array(data), np.array(labels)


def main():
    results = {}
    for seed in SEEDS:
        rng = np.random.default_rng(2000 + seed)
        # test sets shared across all training arms within a seed
        test = {}
        for fam in TEST_FAMILIES:
            d, y = rig.gen_batch(rng, fam, rig.TEST_PER_CLASS)
            test[fam] = (rig.features_enhanced(d), y)
        for scheme in SCHEMES:
            for degree in DEGREES:
                dtr, ytr = gen_batch_poly(rng, degree, scheme,
                                          rig.TRAIN_PER_CLASS)
                Xtr = rig.features_enhanced(dtr)
                assert np.isfinite(Xtr).all()
                net, mu, sd = rig.train_judge(Xtr, ytr, seed=seed)
                for fam in TEST_FAMILIES:
                    r = rig.evaluate(net, mu, sd, test[fam][0], test[fam][1])
                    key = f"{scheme}|poly{degree}->{fam}"
                    results.setdefault(key, []).append(r)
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
    with open(os.path.join(HERE, "degree_sweep_results.json"), "w") as fh:
        json.dump({"degrees": DEGREES, "schemes": SCHEMES,
                   "test_families": TEST_FAMILIES, "seeds": SEEDS,
                   "summary": summary}, fh, indent=2)

    lines = ["# polynomial degree sweep report（2026-12-23 London time）\n",
             "Train families poly4/6/8/10/13, two coefficient schemes (uniform: c_k~U(-1,1);"
             "taylor: c_k~U(-1,1)/k!), enhanced features, 5 seeds,"
             "Other settings match the 2026-12-16 rigorous rerun.\n"]
    for scheme in SCHEMES:
        lines.append(f"## {scheme} coefficients\n")
        lines.append("| train family | " + " | ".join(TEST_FAMILIES) + " |")
        lines.append("|---|" + "---|" * len(TEST_FAMILIES))
        for degree in DEGREES:
            row = []
            for fam in TEST_FAMILIES:
                s = summary[f"{scheme}|poly{degree}->{fam}"]
                row.append(
                    f"{s['overall']['mean']*100:.1f}±"
                    f"{s['overall']['sd']*100:.1f} (confounder "
                    f"{s['confounder']['mean']*100:.1f}±"
                    f"{s['confounder']['sd']*100:.1f} / chain "
                    f"{s['chain']['mean']*100:.1f} / collider "
                    f"{s['collider']['mean']*100:.1f})")
            lines.append(f"| poly{degree} | " + " | ".join(row) + " |")
        lines.append("")
    lines.append("Raw numbers: degree_sweep_results.json (per-seed detail included)。"
                 "Code: exp_degree_sweep.py。")
    with open(os.path.join(HERE, "DEGREE_SWEEP_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("written: degree_sweep_results.json, DEGREE_SWEEP_REPORT.md")


if __name__ == "__main__":
    main()
