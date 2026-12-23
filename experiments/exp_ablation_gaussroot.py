"""Controlled ablation for the Gaussian-root claim (2026-12-23 night).

Motivation: the combo vs the earlier 56.2% differed in training
(mechanism, coefficients, features, root distribution) AND test set
(pure->all, seed 3100->3200), so the improvement cannot be
attributed. This script changes ONE factor at a time from the old
configuration and evaluates every arm on IDENTICAL test sets:

- analytic-pure Gaussian root, seed 3100+seed (the 56.2% test set,
  regenerated exactly as in exp_ideal_checks.py check 4)
- analytic-pure uniform root, frozen seed 2000+seed sequence
- analytic-all Gaussian root, seed 3200+seed (combo test set)

Arms (train seed 4000+seed each, 5 seeds):
base        pure mech, mix50 coeff, uniform root, enhanced features
+randomroot base but randomised root distribution
+rich       base but rich 51-dim features
+taylor     base but taylor100 coefficients
+allmech    base but all-mechanism confounder class
combo       all four changes together
combo+aug   combo + augmentation (blank/mask/warp/noise)

Outputs: ablation_gaussroot_results.json, ABLATION_GAUSSROOT_REPORT.md
"""
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for name, fname in [("ideal", "exp_ideal_checks.py"),
                    ("combo", "exp_combo_augment.py")]:
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    globals()[name] = mod
rig = ideal.rig
SEEDS = [0, 1, 2, 3, 4]

ARMS = {
    # mech, coeff scheme, root dist, features, augment
    "base":        ("pure", "mix50", "uniform", "enhanced", False),
    "+randomroot": ("pure", "mix50", "random", "enhanced", False),
    "+rich":       ("pure", "mix50", "uniform", "rich", False),
    "+taylor":     ("pure", "taylor100", "uniform", "enhanced", False),
    "+allmech":    ("all", "mix50", "uniform", "enhanced", False),
    "combo":       ("all", "taylor100", "random", "rich", False),
    "combo+aug":   ("all", "taylor100", "random", "rich", True),
}


def main():
    results = {}
    for seed in SEEDS:
        tests = {}
        r = np.random.default_rng(3100 + seed)
        tests["pure-gaussroot-3100"] = ideal.gen_batch(
            r, "pure", ideal.analytic_edge, rig.TEST_PER_CLASS,
            root_dist="gauss")
        r = np.random.default_rng(2000 + seed)
        for fam in ["simple_trig", "complex_trig", "analytic"]:
            d, y = rig.gen_batch(r, fam, rig.TEST_PER_CLASS)
        tests["pure-uniform-frozen"] = (d, y)
        r = np.random.default_rng(3200 + seed)
        tests["all-gaussroot-3200"] = ideal.gen_batch(
            r, "all", ideal.analytic_edge, rig.TEST_PER_CLASS,
            root_dist="gauss")

        for arm, (mech, scheme, root, feat, aug) in ARMS.items():
            r = np.random.default_rng(4000 + seed)
            edge = lambda rng, s=scheme: ideal.draw_edge_scheme(rng, s)
            dtr, ytr = ideal.gen_batch(r, mech, edge,
                                       rig.TRAIN_PER_CLASS, root_dist=root)
            if aug:
                dtr = combo.augment(r, dtr)
            ideal.run_arm(results, arm, dtr, ytr, feat, tests, seed)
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
    with open(os.path.join(HERE, "ablation_gaussroot_results.json"), "w") as fh:
        json.dump({"seeds": SEEDS, "summary": summary}, fh, indent=2)

    def cell(key):
        s = summary[key]
        return (f"{s['overall']['mean']*100:.1f}±{s['overall']['sd']*100:.1f} "
                f"(confounder {s['confounder']['mean']*100:.1f}±"
                f"{s['confounder']['sd']*100:.1f} / chain "
                f"{s['chain']['mean']*100:.1f} / collider "
                f"{s['collider']['mean']*100:.1f})")

    test_names = ["pure-gaussroot-3100", "pure-uniform-frozen",
                  "all-gaussroot-3200"]
    lines = ["# Gaussian-root ablation report（2026-12-23 London night）\n",
             "Identical test sets; one factor at a time from the old configuration (pure+mix50+uniform root+enhanced)"
             "added one at a time. 5 seeds, confounder group first.\n",
             "| train | " + " | ".join(test_names) + " |",
             "|---|" + "---|" * len(test_names)]
    for arm in ARMS:
        lines.append(f"| {arm} | " + " | ".join(
            cell(f"{arm}->{t}") for t in test_names) + " |")
    lines.append("\nRaw numbers: ablation_gaussroot_results.json。"
                 "Code: exp_ablation_gaussroot.py。")
    with open(os.path.join(HERE, "ABLATION_GAUSSROOT_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("written: ablation_gaussroot_results.json, "
          "ABLATION_GAUSSROOT_REPORT.md")


if __name__ == "__main__":
    main()
