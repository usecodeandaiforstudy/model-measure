# Splitting Delta: selection versus approximation

`capacity_lens.manifold`

Pure arithmetic: the three losses are measured elsewhere (training stays in `experiments/`), so this module turns
them into the two terms and attaches the caveats the experiments demanded.

## The definitions

$$\Delta = \Delta_{sel} + \Delta_{approx}$$

$$\Delta_{sel} = L_{probe}(\theta_{ERM}) - L_{probe}(\theta^{\dagger})$$

$$\Delta_{approx} = L_{probe}(\theta^{\dagger}) - \min_{\theta} L_{probe}(\theta)$$

`theta_dagger` is the best point on the zero-loss manifold `M_fit = {theta : L_fit(theta) = min L_fit}`. The sum
is an identity, so the split cannot be wrong; only the claim that the terms are independently controllable can be.

## API

| function | meaning |
| --- | --- |
| `decompose_delta(probe_loss_erm, probe_loss_manifold_best, probe_loss_oracle)` | the two terms, the identity residual, and `independent_terms_supported=False` |
| `band_tolerance(fit_loss_star, eps)` | the tolerance band `(1+eps) * L_fit*` used instead of an exact manifold |
| `corrected_gain(probe_gain, factor)` | converts a probe-measured gain to an expected real gain using the measured factor |

## Measured

| quantity | value |
| --- | --- |
| independence of the two terms | **1 clean comparison out of 18** over 45 runs with 95% CIs (refuted) |
| selection term, plain / noise-aug / label-smoothing at h=8 | +0.543 / **+0.121** / **+0.162** |
| approximation term, plain / noise-aug / label-smoothing at h=8 | +0.209 / **+0.422** / **+0.444** |
| probe-measured selection term vs the same solution on test | 0.32-0.60 vs **0.06-0.13** (overstates by 4-5x) |

## Can claim / cannot claim

| can claim | cannot claim |
| --- | --- |
| Delta splits into a selection and an approximation term (an identity) | the terms are independent, or that each obeys only its own intervention |
| capacity reduces the approximation term (-0.21 to -0.43) | it leaves the selection term alone |
| selection-side interventions reduce the selection term (-0.09 to -0.42) | they do so without raising the approximation term |
| a probe-measured gain overstates the real gain by 4-5x | the correction factor transfers to another dataset |

## Scope

MNIST, MLP widths 8/64/256, 2000/2000/2000 splits, 5 seeds; the manifold is a penalty band (epsilon 0.10,
lambda 50), not an exact projection. No CNN and no second dataset.
