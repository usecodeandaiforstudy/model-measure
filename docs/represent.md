# Subset representativeness (rho') and the dual stationarity score

`capacity_lens.represent`

Flags a data subset that looks **unlike** the full task, plus the dual quantity that asks how far a subset-only
solution sits from being stationary for the full loss.

## API

| function | meaning |
| --- | --- |
| `calibrate_threshold(baseline)` | `tau = max(1.5 * q95(baseline), 2.0)`, and whether the baseline is large enough (>= 10) |
| `subset_rho_prime(aligns, baseline)` | `rho' = align / median(baseline)`, dimensionless |
| `align_report(aligns, baseline, window_steps)` | per-subset verdicts, the mandatory validity block, and the boundaries list |
| `window_from_trace(budgets, rhos, threshold)` | turns YOUR measured trace into a validity window instead of trusting the default |
| `subset_stationarity(norm_full_grad_at_subset, baseline)` | the dual of `rho'`: how far a subset solution is from a full-space stationary point |

## Measured

| quantity | value |
| --- | --- |
| threshold plateau across three datasets | lower 1.30-2.61, upper 12.4-15.9 |
| verdict accuracy on the MNIST report | **9/9** |
| stability with enough baseline subsets | CV 8.4% / 8.1% / 3.9% (36% when the baseline is small) |
| repository-default validity window | rank correlation 0.900 to ~100 steps, 0.600 by 1000 (**measured on MNIST/MLP**) |
| scale of `rho'` under class shift | 5.53-29.24 versus 0.86-1.48 for representative subsets |

## Can claim / cannot claim

| can claim | cannot claim |
| --- | --- |
| a flag that a subset is **unlike** the full task | a ranking that selects the best subset |
| a budget-qualified statement, with the window's provenance in the output | that the default window of 100 steps applies to your model |
| a dimensionless score comparable across tasks | a threshold that transfers without a baseline |
| that a subset solution is or is not near a full-space stationary point | a per-subset accuracy prediction |

## Scope

The validity window defaults to 100 steps **measured in this repository** on MNIST with a small MLP; the report
says so explicitly (`window_source`, `window_measured_on`, `caveat`). Pass `window_steps` or call
`window_from_trace` with your own measurements to replace it.
