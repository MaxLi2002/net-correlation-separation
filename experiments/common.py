"""Shared infrastructure for the Chebyshev-uniform experiments.

Data generation (confounder / chain / collider structures, direct
form Y = f(X) + h(Z) + e plus test mechanisms), residual-correlation
separation features, and the feedforward judge.
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn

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




DEGREE = 15
SEEDS = [0, 1, 2, 3, 4]
MECHS = ["pure", "direct", "interaction", "pnl", "heteroskedastic", "all"]
FACT = np.array([math.factorial(k) for k in range(DEGREE + 1)], dtype=float)
POW = np.arange(DEGREE + 1)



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
    n = N_SAMPLES
    g, h, f = edge_fn(rng), edge_fn(rng), edge_fn(rng)
    a1, a2 = rng.uniform(0.7, 1.3, 2)
    Z = draw_root(rng, n, root_dist)
    X = a1 * g(Z) + NOISE * rng.standard_normal(n)
    signal = a2 * h(Z)
    if mech in ("direct", "interaction", "all"):
        eff = 0.7 * f(np.clip(X, -2, 2))
        if mech in ("interaction", "all"):
            eff = eff * (1.0 + 0.5 * np.tanh(Z))
        signal = signal + eff
    sigma = (NOISE * (0.5 + np.abs(Z))
             if mech in ("heteroskedastic", "all") else NOISE)
    Y = signal + sigma * rng.standard_normal(n)
    if mech in ("pnl", "all"):
        Y = np.tanh(Y) + 0.3 * Y
        Y = (Y - Y.mean()) / (Y.std() + 1e-9) * np.std(signal + NOISE)
    return np.column_stack([X, Y, Z])


def gen_dataset(rng, structure, mech, edge_fn, root_dist="uniform"):
    n = N_SAMPLES
    if structure == 0:
        return gen_confounder(rng, mech, edge_fn, root_dist)
    f1, f2 = edge_fn(rng), edge_fn(rng)
    a1, a2 = rng.uniform(0.7, 1.3, 2)
    eps = lambda: NOISE * rng.standard_normal(n)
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
    enh = features_enhanced(D)
    Dz = _zscore(D)
    extra = []
    for a, b, c in PAIRS:
        ra = _residuals(Dz[:, :, a], Dz[:, :, c], _basis_flex, ridge=1.0)
        rb = _residuals(Dz[:, :, b], Dz[:, :, c], _basis_flex, ridge=1.0)
        extra += [_corr(ra**3, rb), _corr(ra, rb**3),
                  _corr(ra**2, rb**2), _corr(np.abs(ra), np.abs(rb)),
                  ra.std(axis=1), rb.std(axis=1)]
    for v in range(3):
        x = Dz[:, :, v]
        extra += [(x**3).mean(axis=1), (x**4).mean(axis=1)]
    return np.nan_to_num(np.column_stack(
        [enh] + [e[:, None] for e in extra])).astype(np.float32)


def features_no_marginal(D):
    """Enhanced minus marginal pair features (indices 9-11, 24-26)."""
    enh = features_enhanced(D)
    keep = [i for i in range(enh.shape[1]) if i not in (9, 10, 11, 24, 25, 26)]
    return enh[:, keep]


FEATURES = {"baseline": features_baseline,
            "enhanced": features_enhanced,
            "rich": features_rich,
            "no_marginal": features_no_marginal}

analytic_edge = lambda rng: draw_function(rng, "analytic")


def run_arm(results, key, train_data, ytr, feat_name, tests, seed):
    Xtr = FEATURES[feat_name](train_data)
    assert np.isfinite(Xtr).all()
    net, mu, sd = train_judge(Xtr, ytr, seed=seed)
    for tname, (dte, yte) in tests.items():
        r = evaluate(net, mu, sd, FEATURES[feat_name](dte), yte)
        results.setdefault(f"{key}->{tname}", []).append(r)


