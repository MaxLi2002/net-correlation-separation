"""Best-combo + data augmentation arm (2026-12-23 London night).

Delete a little, leave blanks, shift the data -- data
augmentation to block shortcut learning (root-marginal leakage).

Combo baseline (from ideal checks): all-mechanism confounder class,
degree-15 taylor100 coefficients, randomised root distribution,
rich 51-dim features. Augmentation arm adds per-dataset:
- row blanking: fraction U(0,0.3) of rows set to column means
  (deletion; batch shape kept, information removed)
- cell masking: fraction U(0,0.1) of cells set to column means
- monotonic warp per variable: x -> x + a*tanh(x), a~U(-0.3,0.3)
  (affine shift/scale is already removed by per-dataset z-scoring
  in the features, so the shift must be nonlinear to bite)
- noise jitter: Gaussian sd U(0,0.15) per dataset

Tests (analytic edge functions, unseen family): all-mechanism clean
uniform root / all-mechanism Gaussian root / all-mechanism with
augmentation applied (missing+warp+noise) / pure clean.
5 seeds, train 600, test 300, judge 30 tanh, pure CrossEntropy.
Report overall + per-class mean+/-sd; confounder group is key.

Outputs: combo_augment_results.json, COMBO_AUGMENT_REPORT.md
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


def augment(rng, D):
    """Per-dataset augmentation on a (G, n, 3) batch."""
    out = D.copy()
    G, n, _ = out.shape
    for i in range(G):
        x = out[i]
        # monotonic warp per variable
        for v in range(3):
            a = rng.uniform(-0.3, 0.3)
            x[:, v] = x[:, v] + a * np.tanh(x[:, v])
        # noise jitter
        x = x + rng.uniform(0, 0.15) * rng.standard_normal(x.shape)
        means = x.mean(axis=0)
        # row blanking (deletion)
        frac = rng.uniform(0, 0.3)
        k = int(frac * n)
        if k > 0:
            rows = rng.choice(n, k, replace=False)
            x[rows] = means
        # cell masking
        mask = rng.random(x.shape) < rng.uniform(0, 0.1)
        x[mask] = np.broadcast_to(means, x.shape)[mask]
        out[i] = x
    return out


def main():
    results = {}
    taylor_edge = lambda rng: ideal.draw_edge_scheme(rng, "taylor100")
    for seed in SEEDS:
        # tests
        r = np.random.default_rng(3000 + seed)
        tests = {}
        tests["analytic-all-clean"] = ideal.gen_batch(
            r, "all", ideal.analytic_edge, rig.TEST_PER_CLASS)
        r = np.random.default_rng(3200 + seed)
        tests["analytic-all-gaussroot"] = ideal.gen_batch(
            r, "all", ideal.analytic_edge, rig.TEST_PER_CLASS,
            root_dist="gauss")
        r = np.random.default_rng(3300 + seed)
        d, y = ideal.gen_batch(r, "all", ideal.analytic_edge,
                               rig.TEST_PER_CLASS)
        tests["analytic-all-augmented"] = (augment(r, d), y)
        r = np.random.default_rng(3000 + seed)
        tests["analytic-pure-clean"] = ideal.gen_batch(
            r, "pure", ideal.analytic_edge, rig.TEST_PER_CLASS)

        for arm in ["combo", "combo+augment"]:
            r = np.random.default_rng(4000 + seed)
            dtr, ytr = ideal.gen_batch(r, "all", taylor_edge,
                                       rig.TRAIN_PER_CLASS,
                                       root_dist="random")
            if arm == "combo+augment":
                dtr = augment(r, dtr)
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
    with open(os.path.join(HERE, "combo_augment_results.json"), "w") as fh:
        json.dump({"seeds": SEEDS, "summary": summary}, fh, indent=2)

    def cell(key):
        s = summary[key]
        return (f"{s['overall']['mean']*100:.1f}±{s['overall']['sd']*100:.1f} "
                f"(confounder {s['confounder']['mean']*100:.1f}±"
                f"{s['confounder']['sd']*100:.1f} / chain "
                f"{s['chain']['mean']*100:.1f} / collider "
                f"{s['collider']['mean']*100:.1f})")

    test_names = ["analytic-all-clean", "analytic-all-gaussroot",
                  "analytic-all-augmented", "analytic-pure-clean"]
    lines = ["# best combo + augmentation report（2026-12-23 London night）\n",
             "Combo baseline: all mechanisms + degree-15 taylor coefficients + randomised roots + rich 51-dim features."
             "Augmentation: row blanking 0-30% + cell masking 0-10% + monotonic warp x+a*tanh(x) + noise jitter."
             "5 seeds, confounder group first.\n",
             "| train | " + " | ".join(test_names) + " |",
             "|---|" + "---|" * len(test_names)]
    for arm in ["combo", "combo+augment"]:
        lines.append(f"| {arm} | " + " | ".join(
            cell(f"{arm}->{t}") for t in test_names) + " |")
    lines.append("\nRaw numbers: combo_augment_results.json. Code: exp_combo_augment.py。")
    with open(os.path.join(HERE, "COMBO_AUGMENT_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("written: combo_augment_results.json, COMBO_AUGMENT_REPORT.md")


if __name__ == "__main__":
    main()
