"""Generate README figures from results/*.json (English labels)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(HERE, "results", name)) as fh:
        return json.load(fh)["summary"]


def pct(summary, key, group="confounder"):
    s = summary[key][group]
    return s["mean"] * 100, s["sd"] * 100


# 1. Degree sweep: uniform collapses, Taylor decay transfers
s = load("degree_sweep_results.json")
degrees = [4, 6, 8, 10, 13]
fig, ax = plt.subplots(figsize=(7, 4.2))
for scheme, label in [("uniform", "Uniform coefficients"),
                      ("taylor", "Taylor-decay coefficients")]:
    means, sds = [], []
    for d in degrees:
        m, sd = pct(s, f"{scheme}|poly{d}->analytic")
        means.append(m); sds.append(sd)
    ax.errorbar(degrees, means, yerr=sds, marker="o", capsize=3, label=label)
ax.set_xlabel("Polynomial degree (training family)")
ax.set_ylabel("Confounder-group accuracy (%)")
ax.set_title("Transfer to analytic functions: coefficient decay matters")
ax.set_ylim(0, 105); ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "degree_sweep.svg"))
plt.close(fig)

# 2. Gaussian-root ablation, one factor at a time
s = load("ablation_gaussroot_results.json")
arms = ["base", "+randomroot", "+rich", "+taylor", "+allmech",
        "combo", "combo+aug"]
labels = ["Base", "+Random roots", "+Rich features", "+Taylor coeff.",
          "+All mechanisms", "Combo", "Combo+augment"]
means = [pct(s, f"{a}->pure-gaussroot-3100")[0] for a in arms]
sds = [pct(s, f"{a}->pure-gaussroot-3100")[1] for a in arms]
coll = [pct(s, f"{a}->pure-gaussroot-3100", "collider")[0] for a in arms]
x = np.arange(len(arms))
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(x - 0.2, means, 0.4, yerr=sds, capsize=3, label="Confounder group")
ax.bar(x + 0.2, coll, 0.4, label="Collider group")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Gaussian-root test: one factor at a time (same test set)")
ax.set_ylim(0, 110); ax.grid(axis="y", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "ablation_gaussroot.svg"))
plt.close(fig)

# 3. Complex training rescues complex tests
s = load("ideal_checks_results.json")
mechs = ["pure", "direct", "interaction", "pnl", "heteroskedastic", "all"]
mat = np.array([[pct(s, f"c1-train-{tr}->analytic-{te}")[0]
                 for te in mechs] for tr in mechs])
fig, ax = plt.subplots(figsize=(6.5, 5.2))
im = ax.imshow(mat, vmin=30, vmax=100, cmap="viridis")
ax.set_xticks(range(len(mechs))); ax.set_xticklabels(mechs, rotation=30, ha="right")
ax.set_yticks(range(len(mechs))); ax.set_yticklabels(mechs)
ax.set_xlabel("Test mechanism"); ax.set_ylabel("Training mechanism")
ax.set_title("Confounder-group accuracy (%)\nanalytic edge functions")
for i in range(len(mechs)):
    for j in range(len(mechs)):
        ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center",
                color="white" if mat[i, j] < 75 else "black", fontsize=9)
fig.colorbar(im, ax=ax, shrink=0.85)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "complex_matrix.svg"))
plt.close(fig)

# 4. Basis x coefficient scheme factorial (Chebyshev vs monomial)
s = load("chebyshev_results.json")
arms = ["monomial-uniform", "monomial-geo", "monomial-taylor",
        "cheb-uniform", "cheb-geo", "cheb-taylor"]
labels = ["Monomial\nuniform", "Monomial\ngeometric", "Monomial\nTaylor decay",
          "Chebyshev\nuniform", "Chebyshev\ngeometric", "Chebyshev\nTaylor decay"]
overall = [pct(s, f"{a}->analytic-all-clean", "overall") for a in arms]
conf = [pct(s, f"{a}->analytic-all-clean") for a in arms]
x = np.arange(len(arms))
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.bar(x - 0.2, [m for m, _ in overall], 0.4,
       yerr=[sd for _, sd in overall], capsize=3, label="Overall")
ax.bar(x + 0.2, [m for m, _ in conf], 0.4,
       yerr=[sd for _, sd in conf], capsize=3, label="Confounder group")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Basis x coefficient scheme, degree 15\nanalytic test, all mechanisms")
ax.set_ylim(0, 115); ax.grid(axis="y", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "chebyshev_factorial.svg"))
plt.close(fig)

# 5. Zero-shot wild families: simplified direct training vs baseline
s = load("direct_cheb_results.json")
arms = ["cheb-uniform-all", "cheb-uniform-direct", "monomial-taylor-all"]
labels = ["Chebyshev uniform,\nfour mechanisms",
          "Chebyshev uniform,\ndirect form only",
          "Monomial Taylor decay,\nfour mechanisms"]
fams = ["analytic", "nonsmooth", "slowdecay", "highfreq"]
fam_labels = ["Analytic", "Non-smooth", "Slow-decay\nrational", "High-frequency"]
x = np.arange(len(fams))
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for i, (arm, label) in enumerate(zip(arms, labels)):
    vals = [pct(s, f"{arm}->{f}") for f in fams]
    ax.bar(x + (i - 1) * 0.27, [m for m, _ in vals], 0.27,
           yerr=[sd for _, sd in vals], capsize=3, label=label)
ax.set_xticks(x); ax.set_xticklabels(fam_labels)
ax.set_ylabel("Confounder-group accuracy (%)")
ax.set_title("Zero-shot transfer to unseen edge-function families")
ax.set_ylim(0, 115); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "zeroshot_wild.svg"))
plt.close(fig)

print("figures written to", FIG)
