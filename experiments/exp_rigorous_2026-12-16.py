"""Rigorous rerun of the 2026-12-16 early-morning FNN judge experiments.

Why this version exists (faults in the quick prototypes, found on re-read):
1. exp_thesis_method.py / model_v3.py generated the "confounder" class as
   Z->X and Y = f(X) + h(Z), i.e. confounder PLUS a direct X->Y effect.
   FRAMEWORK_2026-12-16.md defines the pure confounder as Z->X, Z->Y with
   no direct effect (fixing Z removes the X-Y association). The label did
   not match the framework. This script uses the pure definition as the
   primary task and measures the old definition separately as a diagnostic.
2. Single seed, no spread reported; model_v3.py also selected the best
   epoch on the validation split. Here: 5 seeds, fixed epochs, mean +/- sd,
   no selection on any test set.
3. Function scale / effect strength was uncontrolled (random polynomial
   coefficients can produce near-zero effects, so the nominal label is
   almost independent data). Here every edge function is standardised to
   unit variance on a fixed grid and multiplied by an amplitude drawn from
   U(0.7, 1.3) in the primary arm. An unfiltered arm U(0, 1.5) quantifies
   what weak effects do.
4. Results were reported as overall accuracy only. Here every cell reports
   overall + confounder + chain + collider separately.

Design (all arms share these unless stated):
- Structures (labels): 0 confounder Z->X, Z->Y (pure, no X->Y);
  1 chain X->Y->Z; 2 collider X->Z<-Y.
- Root variables ~ U(-1, 1); each dataset n = 500 samples;
  noise sigma = 0.3 on every non-root variable.
- Function families (each edge drawn independently):
  poly4        sum_{k=0..4} c_k x^k, c_k ~ U(-1, 1)   [pure polynomial]
  simple_trig  sin(a x + p), a ~ U(0.5, 2), p ~ U(0, 2pi)
  complex_trig sin(a x + p) + 0.5 cos(b x + q) + 0.3 sin(2 a x)
  analytic     one of sin(2 a x), cos(a x), tanh(2 a x), exp(-(a x)^2),
               sin((a x)^2), a ~ U(0.8, 1.5)
  Every function is centred and scaled to unit variance over the grid
  x in [-2, 2] before the amplitude is applied, so families differ in
  shape, not in raw scale.
- Train 600 datasets (200/class), test 300 (100/class), per seed/family.
- Judge: FNN, input -> 30 tanh -> 3, Adam lr 0.01, weight decay 1e-4,
  600 full-batch epochs, features standardised with train statistics.
- Feature sets:
  baseline  the 12 features of the prototypes (quadratic-residual
            correlations for each fixed third variable + marginals).
  enhanced  baseline + flexible-basis residualisation (polynomial /
            Fourier / tanh / Gaussian basis, ridge) residual correlations
            + polynomial-kernel HSIC dependence of residuals for each conditioning
            choice + polynomial-kernel HSIC marginal dependence for each pair.
            This is a separation-pattern feature set, not raw samples.

Outputs: rigorous_results_2026-12-16.json, RIGOROUS_REPORT_2026-12-16.md,
scatter_examples_2026-12-16.npz (plotted by plot_scatter_rigorous.py).
Run with the ode-neural-network venv python (numpy + torch).
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [0, 1, 2, 3, 4]
FAMILIES = ["poly4", "simple_trig", "complex_trig", "analytic"]
CLASS_NAMES = ["confounder", "chain", "collider"]
N_SAMPLES = 500
NOISE = 0.3
TRAIN_PER_CLASS = 200
TEST_PER_CLASS = 100
GRID = np.linspace(-2.0, 2.0, 401)


# ---------------------------------------------------------------- functions
def draw_function(rng, family):
    """Return a callable, standardised to unit variance on GRID."""
    if family == "poly4":
        c = rng.uniform(-1, 1, 5)
        raw = lambda x, c=c: sum(c[k] * x**k for k in range(5))
    elif family == "simple_trig":
        a, p = rng.uniform(0.5, 2.0), rng.uniform(0, 2 * math.pi)
        raw = lambda x, a=a, p=p: np.sin(a * x + p)
    elif family == "complex_trig":
        a, b = rng.uniform(1, 3, 2)
        p, q = rng.uniform(0, 2 * math.pi, 2)
        raw = lambda x, a=a, b=b, p=p, q=q: (
            np.sin(a * x + p) + 0.5 * np.cos(b * x + q) + 0.3 * np.sin(2 * a * x)
        )
    elif family == "analytic":
        kind = int(rng.integers(5))
        a = rng.uniform(0.8, 1.5)
        forms = [
            lambda x, a=a: np.sin(2 * a * x),
            lambda x, a=a: np.cos(a * x),
            lambda x, a=a: np.tanh(2 * a * x),
            lambda x, a=a: np.exp(-((a * x) ** 2)),
            lambda x, a=a: np.sin((a * x) ** 2),
        ]
        raw = forms[kind]
    else:
        raise ValueError(family)
    g = raw(GRID)
    mu, sd = float(g.mean()), float(g.std())
    if sd < 1e-8:  # degenerate draw; caller resamples via amplitude floor
        sd = 1.0
    return lambda x, raw=raw, mu=mu, sd=sd: (raw(x) - mu) / sd


def gen_dataset(rng, structure, family, amp_range, direct_effect=False):
    """One dataset, shape (n, 3) columns X, Y, Z."""
    n = N_SAMPLES
    f1 = draw_function(rng, family)
    f2 = draw_function(rng, family)
    a1 = rng.uniform(*amp_range)
    a2 = rng.uniform(*amp_range)
    eps = lambda: NOISE * rng.standard_normal(n)
    if structure == 0:  # confounder Z->X, Z->Y (pure unless direct_effect)
        Z = rng.uniform(-1, 1, n)
        X = a1 * f1(Z) + eps()
        Y = a2 * f2(Z) + eps()
        if direct_effect:  # old prototype definition: add f(X) term
            f3 = draw_function(rng, family)
            Y = Y + 0.7 * f3(np.clip(X, -2, 2))
    elif structure == 1:  # chain X->Y->Z
        X = rng.uniform(-1, 1, n)
        Y = a1 * f1(X) + eps()
        Z = a2 * f2(np.clip(Y, -2, 2)) + eps()
    else:  # collider X->Z<-Y
        X = rng.uniform(-1, 1, n)
        Y = rng.uniform(-1, 1, n)
        Z = a1 * f1(X) + a2 * f2(Y) + eps()
    return np.column_stack([X, Y, Z])


def gen_batch(rng, family, per_class, amp_range=(0.7, 1.3), direct_effect=False):
    data, labels = [], []
    for s in range(3):
        for _ in range(per_class):
            data.append(gen_dataset(rng, s, family, amp_range, direct_effect))
            labels.append(s)
    return np.array(data), np.array(labels)


# ----------------------------------------------------------------- features
def _zscore(D):
    mu = D.mean(axis=1, keepdims=True)
    sd = D.std(axis=1, keepdims=True) + 1e-9
    return (D - mu) / sd


def _corr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).mean(axis=1) / (a.std(axis=1) * b.std(axis=1) + 1e-9)


def _residuals(A, C, basis_fn, ridge=0.0):
    """Residual of A after regressing on basis_fn(C); A, C shape (G, n)."""
    B = basis_fn(C)  # (G, n, d)
    BtB = np.einsum("gni,gnj->gij", B, B)
    if ridge > 0:
        d = B.shape[2]
        pen = np.eye(d) * ridge
        pen[0, 0] = 0.0
        BtB = BtB + pen[None]
    BtA = np.einsum("gni,gn->gi", B, A)
    coef = np.linalg.solve(BtB, BtA[:, :, None])[:, :, 0]
    return A - np.einsum("gni,gi->gn", B, coef)


def _basis_quad(C):
    return np.stack([np.ones_like(C), C, C**2], axis=2)


def _basis_flex(C):
    return np.stack(
        [np.ones_like(C), C, C**2, C**3, np.sin(C), np.cos(C),
         np.sin(2 * C), np.cos(2 * C), np.tanh(C), np.exp(-C**2)],
        axis=2,
    )


def _hsic_poly(a, b):
    """sqrt of degree-3 polynomial-kernel HSIC between a, b, each (G, n).

    Feature map of the standardised variable v is the orthonormal-ish
    moment basis [v, (v^2-1)/sqrt(2), (v^3-3v)/sqrt(6)], so the statistic
    is the Frobenius norm of the cross-covariance of the first three
    moments: it sees nonlinear dependence that plain correlation misses,
    is deterministic, and is cheap. It is a moment kernel, not a full
    Gaussian-kernel HSIC; that limitation is stated in the report.
    """
    def phi(v):
        v = (v - v.mean(axis=1, keepdims=True)) / (v.std(axis=1, keepdims=True) + 1e-9)
        return np.stack([v, (v**2 - 1) / math.sqrt(2),
                         (v**3 - 3 * v) / math.sqrt(6)], axis=2)
    pa, pb = phi(a), phi(b)
    pa = pa - pa.mean(axis=1, keepdims=True)
    pb = pb - pb.mean(axis=1, keepdims=True)
    cross = np.einsum("gni,gnj->gij", pa, pb) / a.shape[1]
    return np.sqrt((cross**2).sum(axis=(1, 2)))


PAIRS = [(0, 1, 2), (1, 2, 0), (0, 2, 1)]  # (A, B, fixed C): XY|Z, YZ|X, XZ|Y


def features_baseline(D):
    D = _zscore(D)
    out = []
    for a, b, c in PAIRS:
        ra = _residuals(D[:, :, a], D[:, :, c], _basis_quad)
        rb = _residuals(D[:, :, b], D[:, :, c], _basis_quad)
        out += [_corr(ra, rb), _corr(ra**2, rb), _corr(ra, rb**2)]
    out += [_corr(D[:, :, 0], D[:, :, 1]),
            _corr(D[:, :, 1], D[:, :, 2]),
            _corr(D[:, :, 0], D[:, :, 2])]
    return np.nan_to_num(np.column_stack(out)).astype(np.float32)


def features_enhanced(D):
    D = _zscore(D)
    base = features_baseline(D)
    extra = []
    for a, b, c in PAIRS:
        ra = _residuals(D[:, :, a], D[:, :, c], _basis_flex, ridge=1.0)
        rb = _residuals(D[:, :, b], D[:, :, c], _basis_flex, ridge=1.0)
        extra += [_corr(ra, rb), _corr(ra**2, rb), _corr(ra, rb**2),
                  _hsic_poly(ra, rb)]
    extra += [_hsic_poly(D[:, :, 0], D[:, :, 1]),
              _hsic_poly(D[:, :, 1], D[:, :, 2]),
              _hsic_poly(D[:, :, 0], D[:, :, 2])]
    return np.nan_to_num(np.column_stack([base] + [e[:, None] for e in extra])
                         ).astype(np.float32)


FEATURE_FNS = {"baseline": features_baseline, "enhanced": features_enhanced}


# -------------------------------------------------------------------- judge
def train_judge(Xtr, ytr, seed):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 30), nn.Tanh(), nn.Linear(30, 3))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-4)
    xt = torch.tensor((Xtr - mu) / sd)
    yt = torch.tensor(ytr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(600):
        loss = loss_fn(net(xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, mu, sd


def evaluate(net, mu, sd, X, y):
    with torch.no_grad():
        pred = net(torch.tensor((X - mu) / sd)).argmax(1).numpy()
    res = {"overall": float((pred == y).mean())}
    for s, name in enumerate(CLASS_NAMES):
        m = y == s
        res[name] = float((pred[m] == s).mean())
    return res


# --------------------------------------------------------------------- main
def main():
    results = {"config": {
        "seeds": SEEDS, "families": FAMILIES, "n_samples": N_SAMPLES,
        "noise": NOISE, "train_per_class": TRAIN_PER_CLASS,
        "test_per_class": TEST_PER_CLASS,
        "primary_amplitude": [0.7, 1.3], "unfiltered_amplitude": [0.0, 1.5],
        "structures": "0 pure confounder Z->X,Z->Y; 1 chain X->Y->Z; "
                      "2 collider X->Z<-Y",
    }, "matrix": {}, "ablations": {}}

    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        train_data, test_data = {}, {}
        for fam in FAMILIES:
            train_data[fam] = gen_batch(rng, fam, TRAIN_PER_CLASS)
            test_data[fam] = gen_batch(rng, fam, TEST_PER_CLASS)
        # diagnostic sets for this seed
        test_direct = gen_batch(rng, "analytic", TEST_PER_CLASS,
                                direct_effect=True)
        train_unfilt = gen_batch(rng, "poly4", TRAIN_PER_CLASS,
                                 amp_range=(0.0, 1.5))
        test_unfilt = gen_batch(rng, "analytic", TEST_PER_CLASS,
                                amp_range=(0.0, 1.5))

        feats = {}
        for name, fn in FEATURE_FNS.items():
            feats[name] = {
                "train": {f: fn(train_data[f][0]) for f in FAMILIES},
                "test": {f: fn(test_data[f][0]) for f in FAMILIES},
                "test_direct": fn(test_direct[0]),
                "train_unfilt": fn(train_unfilt[0]),
                "test_unfilt": fn(test_unfilt[0]),
            }
            for split in feats[name].values():
                arrs = split.values() if isinstance(split, dict) else [split]
                for arr in arrs:
                    assert np.isfinite(arr).all(), "non-finite features"

        for name in FEATURE_FNS:
            for tr_fam in FAMILIES:
                net, mu, sd = train_judge(
                    feats[name]["train"][tr_fam], train_data[tr_fam][1],
                    seed=seed)
                for te_fam in FAMILIES:
                    r = evaluate(net, mu, sd, feats[name]["test"][te_fam],
                                 test_data[te_fam][1])
                    key = f"{name}|{tr_fam}->{te_fam}"
                    results["matrix"].setdefault(key, []).append(r)
            # ablations, enhanced + baseline both recorded
            net, mu, sd = train_judge(feats[name]["train"]["poly4"],
                                      train_data["poly4"][1], seed=seed)
            r = evaluate(net, mu, sd, feats[name]["test_direct"],
                         test_direct[1])
            results["ablations"].setdefault(
                f"{name}|poly4->analytic_direct_effect_confounder", []).append(r)
            net, mu, sd = train_judge(feats[name]["train_unfilt"],
                                      train_unfilt[1], seed=seed)
            r = evaluate(net, mu, sd, feats[name]["test_unfilt"],
                         test_unfilt[1])
            results["ablations"].setdefault(
                f"{name}|poly4_unfiltered->analytic_unfiltered", []).append(r)
        print(f"seed {seed} done", flush=True)

    def agg(runs):
        out = {}
        for k in ["overall"] + CLASS_NAMES:
            vals = np.array([r[k] for r in runs])
            out[k] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
                      "per_seed": [float(v) for v in vals]}
        return out

    summary = {k: agg(v) for k, v in results["matrix"].items()}
    abl = {k: agg(v) for k, v in results["ablations"].items()}
    with open(os.path.join(HERE, "rigorous_results_2026-12-16.json"), "w") as fh:
        json.dump({"config": results["config"], "matrix": summary,
                   "ablations": abl}, fh, indent=2)

    # scatter examples: fixed, fully written-out equations, pure confounder
    rng = np.random.default_rng(7)
    Z = rng.uniform(-1, 1, N_SAMPLES)
    poly_ex = np.column_stack([
        Z**3 - 0.5 * Z + NOISE * rng.standard_normal(N_SAMPLES),      # X=g(Z)
        -0.8 * Z**2 + 0.6 * Z + NOISE * rng.standard_normal(N_SAMPLES),  # Y=h(Z)
        Z])
    Z2 = rng.uniform(-1, 1, N_SAMPLES)
    trig_ex = np.column_stack([
        np.sin(1.5 * Z2 + 0.4) + NOISE * rng.standard_normal(N_SAMPLES),
        np.cos(1.2 * Z2 - 0.3) + NOISE * rng.standard_normal(N_SAMPLES),
        Z2])
    np.savez(os.path.join(HERE, "scatter_examples_2026-12-16.npz"),
             poly=poly_ex, trig=trig_ex)

    def cell(key):
        s = summary[key]
        return (f"{s['overall']['mean']*100:.1f}±{s['overall']['sd']*100:.1f} "
                f"(confounder {s['confounder']['mean']*100:.1f}±"
                f"{s['confounder']['sd']*100:.1f} / chain "
                f"{s['chain']['mean']*100:.1f} / collider "
                f"{s['collider']['mean']*100:.1f})")

    lines = []
    lines.append("# FNN judge rigorous rerun report（2026-12-16 London time）\n")
    lines.append("## Three problems in the earlier prototype\n")
    lines.append("1. Confounder label mismatch: the prototype generated Z->X and "
                 "Y=f(X)+h(Z) (confounding plus direct effect); the framework's pure confounder is "
                 "Z->X, Z->Y, no direct effect. The main experiment uses the pure form,"
                 "the old definition is a separate diagnostic arm.")
    lines.append("2. Single seed, no spread, best epoch selected on validation."
                 "Here: 5 seeds, fixed 600 epochs, no epoch selection, mean+/-sd.")
    lines.append("3. Effect strength uncontrolled: random coefficients can give near-zero effects; nominal label is"
                 "confounding with near-independent data. Here each edge is standardised to unit variance,"
                 "amplitude U(0.7,1.3); an unfiltered U(0,1.5) arm quantifies weak effects.\n")
    lines.append("## Design\n")
    lines.append("- structures: confounder Z->X, Z->Y (pure); chain X->Y->Z; collider X->Z<-Y.")
    lines.append("- each dataset n=500, noise sigma=0.3, roots U(-1,1);"
                 "Train 600 datasets (200/class), test 300 (100/class), 5 seeds.")
    lines.append("- families: poly4 pure quartic (coefficients U(-1,1));"
                 "simple_trig sin(ax+p); complex_trig three-term trig mix;"
                 "analytic mixes five analytic forms. Families differ in shape, not raw scale.")
    lines.append("- judge FNN: features -> 30 tanh -> 3, Adam lr=0.01, 600 epochs.")
    lines.append("- baseline features = prototype 12 dims (quadratic residual + marginal correlations);"
                 "enhanced = baseline + flexible-basis residual correlations + residual polynomial-kernel HSIC "
                 "dependence (one per separation) + marginal polynomial-kernel HSIC.\n")
    for name in FEATURE_FNS:
        lines.append(f"## {name} features: train family -> test family (overall, per-class in brackets)\n")
        lines.append("| train\\test | " + " | ".join(FAMILIES) + " |")
        lines.append("|---|" + "---|" * len(FAMILIES))
        for tr in FAMILIES:
            row = [cell(f"{name}|{tr}->{te}") for te in FAMILIES]
            lines.append(f"| {tr} | " + " | ".join(row) + " |")
        lines.append("")
    lines.append("## Diagnostic arms\n")
    for k, s in abl.items():
        lines.append(f"- {k}: overall {s['overall']['mean']*100:.1f}±"
                     f"{s['overall']['sd']*100:.1f}, confounder "
                     f"{s['confounder']['mean']*100:.1f}±"
                     f"{s['confounder']['sd']*100:.1f}，chain "
                     f"{s['chain']['mean']*100:.1f}，collider "
                     f"{s['collider']['mean']*100:.1f}")
    lines.append("")
    lines.append("Reading: compare the unfiltered arm with the main poly4->analytic cell;"
                 "the gap is the cost of weak-effect pollution; direct_effect vs main"
                 "same cell; the gap is the old label definition itself.")
    lines.append("\n## Limitations\n")
    lines.append("- root position varies by structure (confounder root Z, chain root X,"
                 "collider roots X and Y); the judge may use marginal shape, not only the"
                 "separation pattern. Next control: permute variable roles or match marginals and retest.")
    lines.append("- HSIC uses a degree-3 polynomial moment kernel, not Gaussian-kernel HSIC;"
                 "higher-order dependence may be missed.")
    lines.append("- transfer within simulation is not transfer to real data.")
    lines.append("\nRaw numbers: rigorous_results_2026-12-16.json (per-seed detail included)。"
                 "Code: exp_rigorous_2026-12-16.py。")
    with open(os.path.join(HERE, "RIGOROUS_REPORT_2026-12-16.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("written: rigorous_results_2026-12-16.json, "
          "RIGOROUS_REPORT_2026-12-16.md, scatter_examples_2026-12-16.npz")


if __name__ == "__main__":
    main()
