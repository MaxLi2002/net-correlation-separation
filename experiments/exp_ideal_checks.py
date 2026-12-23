"""Ideal-model checks 1-4 (2026-12-24 London time, night of 23 Dec).

Four parallel comparisons, one factor changed at a time, 5 seeds,
train 600 (200/class), test 300 (100/class), n=500, noise 0.3,
amplitude U(0.7,1.3), judge input->30 tanh->3, Adam lr=0.01,
600 epochs, pure CrossEntropy. Report overall + per-class mean+/-sd.
Confounder-group accuracy is the key criterion.

Check 1 complex->complex: train confounder mechanism in
{pure,direct,interaction,pnl,heteroskedastic,all} (v2 training:
degree-15, taylor/geometric mixture), test confounder mechanism in
the same set but with analytic-family edge functions (unseen family);
chain/collider pure analytic in every test set. Question: does
matching-mechanism training beat pure training on complex tests?

Check 2 coefficient sensitivity: pure structure, degree 15, schemes
taylor100 / mix75t / mix50 / mix25t / geo100(rho U(1.5,3)) /
geo-low(rho U(1.2,1.8)) / geo-high(rho U(2.5,4)). Frozen test
families simple_trig/complex_trig/analytic (seed 2000+seed, as in
degree sweep and v2).

Check 3 feature compression: train pure and all; features baseline
(12) / enhanced (27) / rich (enhanced + residual higher-moment
correlations, residual variance ratios, univariate skew/kurtosis).
Test analytic pure and analytic all-mechanism. Same judge.

Check 4 root-marginal leakage: train pure with root distribution
fixed U(-1,1) vs randomised per dataset {U(-1,1), clipped
N(0,0.6), scaled Beta(2,5)}; features enhanced vs enhanced with
marginal pair features removed. Test analytic with uniform roots
(frozen) vs Gaussian roots (shifted). If accuracy depends on root
marginals, the shifted test drops and randomised-root training or
marginal removal should recover it.

Outputs: ideal_checks_results.json, IDEAL_CHECKS_REPORT.md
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

DEGREE = 15
SEEDS = [0, 1, 2, 3, 4]
MECHS = ["pure", "direct", "interaction", "pnl", "heteroskedastic", "all"]
FACT = np.array([math.factorial(k) for k in range(DEGREE + 1)], dtype=float)
POW = np.arange(DEGREE + 1)


def draw_edge_scheme(rng, scheme):
    """Degree-15 polynomial edge under a coefficient scheme."""
    c = rng.uniform(-1, 1, DEGREE + 1)
    if scheme == "taylor100":
        c = c / FACT
    elif scheme.startswith("mix"):
        p_taylor = {"mix75t": 0.75, "mix50": 0.5, "mix25t": 0.25}[scheme]
        if rng.random() < p_taylor:
            c = c / FACT
        else:
            c = c * rng.uniform(1.5, 3.0) ** (-POW)
    elif scheme in ("geo100", "geo-low", "geo-high"):
        lo, hi = {"geo100": (1.5, 3.0), "geo-low": (1.2, 1.8),
                  "geo-high": (2.5, 4.0)}[scheme]
        c = c * rng.uniform(lo, hi) ** (-POW)
    else:
        raise ValueError(scheme)
    raw = lambda x, c=c: sum(c[k] * x**k for k in range(len(c)))
    g = raw(rig.GRID)
    mu, sd = float(g.mean()), float(g.std()) or 1.0
    return lambda x, raw=raw, mu=mu, sd=sd: (raw(x) - mu) / sd


def draw_root(rng, n, dist):
    if dist == "uniform":
        return rng.uniform(-1, 1, n)
    if dist == "gauss":
        return np.clip(rng.normal(0, 0.6, n), -1.5, 1.5)
    if dist == "beta":
        return rng.beta(2, 5, n) * 2 - 1
    if dist == "random":
        return draw_root(rng, n, ["uniform", "gauss", "beta"][int(rng.integers(3))])
    raise ValueError(dist)


def gen_confounder(rng, mech, edge_fn, root_dist="uniform"):
    n = rig.N_SAMPLES
    g, h, f = edge_fn(rng), edge_fn(rng), edge_fn(rng)
    a1, a2 = rng.uniform(0.7, 1.3, 2)
    Z = draw_root(rng, n, root_dist)
    X = a1 * g(Z) + rig.NOISE * rng.standard_normal(n)
    signal = a2 * h(Z)
    if mech in ("direct", "interaction", "all"):
        eff = 0.7 * f(np.clip(X, -2, 2))
        if mech in ("interaction", "all"):
            eff = eff * (1.0 + 0.5 * np.tanh(Z))
        signal = signal + eff
    sigma = (rig.NOISE * (0.5 + np.abs(Z))
             if mech in ("heteroskedastic", "all") else rig.NOISE)
    Y = signal + sigma * rng.standard_normal(n)
    if mech in ("pnl", "all"):
        Y = np.tanh(Y) + 0.3 * Y
        Y = (Y - Y.mean()) / (Y.std() + 1e-9) * np.std(signal + rig.NOISE)
    return np.column_stack([X, Y, Z])


def gen_dataset(rng, structure, mech, edge_fn, root_dist="uniform"):
    n = rig.N_SAMPLES
    if structure == 0:
        return gen_confounder(rng, mech, edge_fn, root_dist)
    f1, f2 = edge_fn(rng), edge_fn(rng)
    a1, a2 = rng.uniform(0.7, 1.3, 2)
    eps = lambda: rig.NOISE * rng.standard_normal(n)
    if structure == 1:
        X = draw_root(rng, n, root_dist)
        Y = a1 * f1(X) + eps()
        Z = a2 * f2(np.clip(Y, -2, 2)) + eps()
    else:
        X = draw_root(rng, n, root_dist)
        Y = draw_root(rng, n, root_dist)
        Z = a1 * f1(X) + a2 * f2(Y) + eps()
    return np.column_stack([X, Y, Z])


def gen_batch(rng, mech, edge_fn, per_class, root_dist="uniform"):
    data, labels = [], []
    for s in range(3):
        for _ in range(per_class):
            data.append(gen_dataset(rng, s, mech, edge_fn, root_dist))
            labels.append(s)
    return np.array(data), np.array(labels)


# ------------------------------------------------------------- features
def features_rich(D):
    """Enhanced + higher-moment residual correlations etc."""
    enh = rig.features_enhanced(D)
    Dz = rig._zscore(D)
    extra = []
    for a, b, c in rig.PAIRS:
        ra = rig._residuals(Dz[:, :, a], Dz[:, :, c], rig._basis_flex, ridge=1.0)
        rb = rig._residuals(Dz[:, :, b], Dz[:, :, c], rig._basis_flex, ridge=1.0)
        extra += [rig._corr(ra**3, rb), rig._corr(ra, rb**3),
                  rig._corr(ra**2, rb**2), rig._corr(np.abs(ra), np.abs(rb)),
                  ra.std(axis=1), rb.std(axis=1)]
    for v in range(3):
        x = Dz[:, :, v]
        extra += [(x**3).mean(axis=1), (x**4).mean(axis=1)]
    return np.nan_to_num(np.column_stack(
        [enh] + [e[:, None] for e in extra])).astype(np.float32)


def features_no_marginal(D):
    """Enhanced minus marginal pair features (indices 9-11, 24-26)."""
    enh = rig.features_enhanced(D)
    keep = [i for i in range(enh.shape[1]) if i not in (9, 10, 11, 24, 25, 26)]
    return enh[:, keep]


FEATURES = {"baseline": rig.features_baseline,
            "enhanced": rig.features_enhanced,
            "rich": features_rich,
            "no_marginal": features_no_marginal}

v2_edge = lambda rng: draw_edge_scheme(rng, "mix50")
analytic_edge = lambda rng: rig.draw_function(rng, "analytic")


def run_arm(results, key, train_data, ytr, feat_name, tests, seed):
    Xtr = FEATURES[feat_name](train_data)
    assert np.isfinite(Xtr).all()
    net, mu, sd = rig.train_judge(Xtr, ytr, seed=seed)
    for tname, (dte, yte) in tests.items():
        r = rig.evaluate(net, mu, sd, FEATURES[feat_name](dte), yte)
        results.setdefault(f"{key}->{tname}", []).append(r)


def main():
    results = {}
    for seed in SEEDS:
        # frozen pure test families (seed 2000+seed, as before)
        rng = np.random.default_rng(2000 + seed)
        frozen = {}
        for fam in ["simple_trig", "complex_trig", "analytic"]:
            frozen[fam] = rig.gen_batch(rng, fam, rig.TEST_PER_CLASS)
        # analytic mechanism test sets
        mech_tests = {}
        for mech in MECHS:
            r = np.random.default_rng(3000 + seed)
            mech_tests[f"analytic-{mech}"] = gen_batch(
                r, mech, analytic_edge, rig.TEST_PER_CLASS)
        # gaussian-root analytic test
        r = np.random.default_rng(3100 + seed)
        gauss_test = {"analytic-gaussroot": gen_batch(
            r, "pure", analytic_edge, rig.TEST_PER_CLASS, root_dist="gauss")}

        # ---- check 1: complex train -> complex test
        for mech in MECHS:
            r = np.random.default_rng(4000 + seed)
            dtr, ytr = gen_batch(r, mech, v2_edge, rig.TRAIN_PER_CLASS)
            run_arm(results, f"c1-train-{mech}", dtr, ytr, "enhanced",
                    mech_tests, seed)
        print(f"seed {seed} check1 done", flush=True)

        # ---- check 2: coefficient schemes (pure structure)
        for scheme in ["taylor100", "mix75t", "mix50", "mix25t",
                       "geo100", "geo-low", "geo-high"]:
            r = np.random.default_rng(4000 + seed)
            dtr, ytr = gen_batch(r, "pure",
                                 lambda rng, s=scheme: draw_edge_scheme(rng, s),
                                 rig.TRAIN_PER_CLASS)
            run_arm(results, f"c2-{scheme}", dtr, ytr, "enhanced",
                    frozen, seed)
        print(f"seed {seed} check2 done", flush=True)

        # ---- check 3: feature compression
        tests3 = {"analytic-pure": mech_tests["analytic-pure"],
                  "analytic-all": mech_tests["analytic-all"]}
        for mech in ["pure", "all"]:
            r = np.random.default_rng(4000 + seed)
            dtr, ytr = gen_batch(r, mech, v2_edge, rig.TRAIN_PER_CLASS)
            for feat in ["baseline", "enhanced", "rich"]:
                run_arm(results, f"c3-{mech}-{feat}", dtr, ytr, feat,
                        tests3, seed)
        print(f"seed {seed} check3 done", flush=True)

        # ---- check 4: root-marginal leakage
        tests4 = {"analytic": frozen["analytic"], **gauss_test}
        for root in ["uniform", "random"]:
            r = np.random.default_rng(4000 + seed)
            dtr, ytr = gen_batch(r, "pure", v2_edge, rig.TRAIN_PER_CLASS,
                                 root_dist=root)
            for feat in ["enhanced", "no_marginal"]:
                run_arm(results, f"c4-root-{root}-{feat}", dtr, ytr, feat,
                        tests4, seed)
        print(f"seed {seed} check4 done", flush=True)

    def agg(runs):
        out = {}
        for k in ["overall"] + rig.CLASS_NAMES:
            vals = np.array([r[k] for r in runs])
            out[k] = {"mean": float(vals.mean()),
                      "sd": float(vals.std(ddof=1)),
                      "per_seed": [float(v) for v in vals]}
        return out

    summary = {k: agg(v) for k, v in results.items()}
    with open(os.path.join(HERE, "ideal_checks_results.json"), "w") as fh:
        json.dump({"seeds": SEEDS, "summary": summary}, fh, indent=2)

    def cell(key):
        s = summary[key]
        return (f"{s['overall']['mean']*100:.1f}±{s['overall']['sd']*100:.1f} "
                f"(confounder {s['confounder']['mean']*100:.1f}±"
                f"{s['confounder']['sd']*100:.1f} / chain "
                f"{s['chain']['mean']*100:.1f} / collider "
                f"{s['collider']['mean']*100:.1f})")

    lines = ["# ideal-model checks report（2026-12-23 London night）\n",
             "Criterion: confounder-group accuracy first (100/class), overall second,"
             "seed sd for stability, cross-family transfer as premise. 5 seeds mean+/-sd.\n",
             "## 1 complex train -> complex test (analytic edges, mechanism in confounder class)\n",
             "| train\\test | " + " | ".join(MECHS) + " |",
             "|---|" + "---|" * len(MECHS)]
    for tr in MECHS:
        lines.append(f"| {tr} | " + " | ".join(
            cell(f"c1-train-{tr}->analytic-{te}") for te in MECHS) + " |")
    lines += ["\n## 2 coefficient scheme sensitivity (pure structure, degree 15)\n",
              "| scheme | simple_trig | complex_trig | analytic |",
              "|---|---|---|---|"]
    for scheme in ["taylor100", "mix75t", "mix50", "mix25t",
                   "geo100", "geo-low", "geo-high"]:
        lines.append(f"| {scheme} | " + " | ".join(
            cell(f"c2-{scheme}->{fam}")
            for fam in ["simple_trig", "complex_trig", "analytic"]) + " |")
    lines += ["\n## 3 feature compression (baseline 12 / enhanced 27 / rich 51)\n",
              "| train-features | analytic-pure | analytic-all |",
              "|---|---|---|"]
    for mech in ["pure", "all"]:
        for feat in ["baseline", "enhanced", "rich"]:
            lines.append(f"| {mech}-{feat} | "
                         + cell(f"c3-{mech}-{feat}->analytic-pure") + " | "
                         + cell(f"c3-{mech}-{feat}->analytic-all") + " |")
    lines += ["\n## 4 root-marginal leakage\n",
              "| train root-features | analytic uniform root | analytic Gaussian root |",
              "|---|---|---|"]
    for root in ["uniform", "random"]:
        for feat in ["enhanced", "no_marginal"]:
            lines.append(f"| {root}-{feat} | "
                         + cell(f"c4-root-{root}-{feat}->analytic") + " | "
                         + cell(f"c4-root-{root}-{feat}->analytic-gaussroot")
                         + " |")
    lines.append("\nRaw numbers: ideal_checks_results.json. Code: exp_ideal_checks.py。")
    with open(os.path.join(HERE, "IDEAL_CHECKS_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("written: ideal_checks_results.json, IDEAL_CHECKS_REPORT.md")


if __name__ == "__main__":
    main()
