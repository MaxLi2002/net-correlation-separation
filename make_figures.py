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


# 1. Uniform coefficients: monomial basis collapses, Chebyshev works
s = load("chebyshev_results.json")
arms = ["monomial-uniform", "cheb-uniform"]
labels = ["Monomial basis\nuniform coefficients",
          "Chebyshev basis\nuniform coefficients"]
overall = [pct(s, f"{a}->analytic-all-clean", "overall") for a in arms]
conf = [pct(s, f"{a}->analytic-all-clean") for a in arms]
x = np.arange(len(arms))
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.bar(x - 0.2, [m for m, _ in overall], 0.4,
       yerr=[sd for _, sd in overall], capsize=3, label="Overall")
ax.bar(x + 0.2, [m for m, _ in conf], 0.4,
       yerr=[sd for _, sd in conf], capsize=3, label="Confounder group")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Uniform coefficients at degree 15: basis matters\nanalytic test, all mechanisms")
ax.set_ylim(0, 115); ax.grid(axis="y", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "chebyshev_uniform.svg"))
plt.close(fig)

# 2. Zero-shot wild families, Chebyshev-uniform direct training
s = load("direct_cheb_results.json")
fams = ["analytic", "nonsmooth", "slowdecay", "highfreq"]
fam_labels = ["Analytic", "Non-smooth", "Slow-decay\nrational", "High-frequency"]
overall = [pct(s, f"cheb-uniform-direct->{f}", "overall") for f in fams]
conf = [pct(s, f"cheb-uniform-direct->{f}") for f in fams]
x = np.arange(len(fams))
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.bar(x - 0.2, [m for m, _ in overall], 0.4,
       yerr=[sd for _, sd in overall], capsize=3, label="Overall")
ax.bar(x + 0.2, [m for m, _ in conf], 0.4,
       yerr=[sd for _, sd in conf], capsize=3, label="Confounder group")
ax.set_xticks(x); ax.set_xticklabels(fam_labels)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Zero-shot transfer to unseen edge-function families\nChebyshev uniform, direct-form training")
ax.set_ylim(0, 115); ax.grid(axis="y", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "zeroshot_wild.svg"))
plt.close(fig)

print("figures written to", FIG)
