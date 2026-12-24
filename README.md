# Net Correlation Separation

Separating net correlation from confounding in three-variable systems:
given X, Y and a suspected confounder Z, decide which pair is purely
related and which variable is the confounder.

The observed X-Y association mixes two parts: a direct effect and
common variation through Z. This project studies how to separate
them.

![Feedforward judge diagram](figures/fnn-judge-diagram.svg)

## Approach

1. **Simulated training set.** Edge functions are degree-15
   polynomials. The current best design samples coefficients
   uniformly in a Chebyshev basis and trains only on the direct
   form Y = f(X) + h(Z) + e (see findings below). An earlier design
   used Taylor-magnitude coefficient decay (c_k ~ U(-1,1)/k!) in a
   monomial basis with four combined mechanisms. Each simulated
   dataset has a known structure label: confounder, chain, or
   collider.
2. **Separation features.** For each choice of fixed third variable,
   both other variables are regressed on it and the residual
   correlation is measured: how much relation remains after the
   fixed variable is explained away. Fixing the common cause
   removes the shared part, fixing the middle variable breaks a
   chain, and fixing a collider creates dependence that was not
   there. Residual correlations, higher moments and HSIC across
   the three choices form the pattern that identifies the
   structure.
3. **Supervised judge.** A small feedforward network learns the
   judgement from labelled simulations and transfers to function
   families it never saw in training.

Four confounder mechanisms from the causal literature were tested
as training data, combined: direct effect plus confounding
(Y = f(X) + h(Z) + e), effect modification, post-nonlinear
distortion (Zhang & Hyvarinen, 2009), and heteroskedastic noise.
Test data still combines all four; training on the direct form
alone transfers better (below).

## Results so far (simulation only)

Evaluation: 5 seeds, 100 test datasets per class, confounder-group
accuracy is the primary criterion.

| Test condition | Overall | Confounder group |
|---|---|---|
| Analytic functions, all mechanisms | 98.7% | 96.6% |
| Gaussian root distribution (shifted) | 99.5% | 99.4% |
| Augmented test data (blanking, masking, warp, noise) | 94.1% | 95.2% |
| Pure confounding, analytic functions | 98.9% | 98.2% |

![Degree sweep](figures/degree_sweep.svg)

![Complex training matrix](figures/complex_matrix.svg)

![Gaussian-root ablation](figures/ablation_gaussroot.svg)

![Chebyshev factorial](figures/chebyshev_factorial.svg)

![Zero-shot wild families](figures/zeroshot_wild.svg)

Key findings from the ablation studies in `experiments/`:

- Coefficient decay, not polynomial degree, drives transfer.
  Non-decaying coefficients collapse as degree rises
  (39% at degree 13); Taylor-decay coefficients stay above 97%.
- Training on complex mechanisms and testing on pure structures
  looks worse; testing on complex structures shows the matching
  training rescues confounder accuracy from 41-47% to 88%.
- Root-variable marginal leakage is real: shifting the root
  distribution dropped confounder accuracy from 83% to 56%.
  Randomised root distributions, rich features, complex-mechanism
  training and data augmentation together remove the shortcut;
  no single factor does it alone.
- Basis choice is the root cause of the uniform-coefficient
  collapse, not coverage. Monomial uniform coefficients at
  degree 15 score 24% overall; Chebyshev uniform coefficients
  score 87% overall with 97.8% confounder accuracy. The monomial
  basis concentrates high-degree terms at the interval endpoints
  (Runge-type behaviour); Chebyshev basis functions are bounded
  across the interval.
- Wider coverage wins zero-shot in some directions, not all.
  Chebyshev-uniform training reaches 99.7% on high-frequency
  edges never seen in training (monomial Taylor-decay: 90.5%),
  matches on non-smooth edges for the confounder group
  (98.2% vs 98.4%), and loses on slow-decay rational edges
  such as the Runge function (74.2% vs 93.6% confounder).
- Training follows the direct form only, Y = f(X) + h(Z) + e,
  with Chebyshev-uniform edges. On wild-family tests combining
  all four mechanisms, confounder accuracy is 99.0% (analytic),
  99.4% (non-smooth) and 100% (high-frequency).

## Status and limits

This is a simulation-validated research prototype. It has not been
validated on real data and does not claim causal identification.
Non-smooth functions, small samples and multi-dimensional
confounders are open boundary tests.

## Next steps

1. **PINN penalty with KPC.** Add a kernel partial correlation
   penalty to the judge loss, approximated with random Fourier
   features: loss = CrossEntropy + lambda * KPC, with lambda
   scheduled adaptively. The penalty encodes the separation
   constraint directly in training instead of only through
   features. Planned as a controlled comparison against
   the current pure-CrossEntropy judge, one factor changed.
2. **Boundary tests.** Sample-size scan below n=500; stronger
   corruption than the current augmentation test; slow-decay
   rational edges are the current blind spot of Chebyshev-uniform
   sampling.
3. **Wider structures.** Multi-dimensional and multiple
   confounders, latent confounders with proxies, measurement
   error on Z.
4. **Real data.** Only after the ideal-model boundary is mapped,
   so failures can be attributed to the method or the data.

## Layout

- `experiments/` — experiment scripts, in chronological order
- `results/` — raw result JSON for each experiment
- `figures/` — figures generated by `make_figures.py` from `results/`

Requires Python 3 with NumPy, PyTorch and Matplotlib.
