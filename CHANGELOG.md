# Changelog
## Unreleased (1.2.0) -- per-batch Delta and the ambiguity floor

### Added
- `capacity_lens.batch_delta`: per-batch cost accounting for data work plus an online training meter.
  `per_batch_delta` (Delta(b) = probe loss of a batch-only solution minus the full-pool solution),
  `delta_summary` (mean/sd/coefficient of variation/extremes), `rank_batches`, `select_batches`
  (high/low/middle/random strata, deterministic), `online_step_delta` (per-step `-lr * <g_probe, g_b>`),
  `track_probe`, `probe_signal`. Measured: CV 0.213 and reproducible; stratified high-Delta beats low-Delta by
  +0.0107 at equal size and equal class entropy; within-class hard examples beat easy ones by +0.0552;
  weighting by Delta is **worse** than random (0.8712 vs 0.8752); the online value tracks the real probe loss
  with Spearman -0.969 but is a meter, not a bad-data detector.
- `capacity_lens.ambiguity`: the one **unconditional** bound in the library. If a fraction `eta` of the evaluation
  set is genuinely ambiguous between two labels, then `P_e >= eta/2` for ANY model, plus `accuracy_ceiling` and a
  `check_floor` audit. Held in 7/7 injection settings for `eta = 0.0 ... 0.6`. Needs no assumption about the
  model, the optimiser or the hypothesis class.
- Docs: `docs/batch_delta`, `docs/delta-decomposition`, `docs/ambiguity` (+ `_cn`), each with a
  "can claim / cannot claim" pair of tables.

- `capacity_lens.manifold`: `decompose_delta` (selection + approximation, an identity, with
  `independent_terms_supported=False` because the independence claim was refuted: 1 clean
  comparison out of 18), `band_tolerance`, and `corrected_gain` (probe-measured gains
  overstate the real gain by 4-5x).
- `capacity_lens.represent` gains `window_from_trace` (turn a measured trace into a validity
  window) and `subset_stationarity` (the dual of rho'). The report now states where the default
  window of 100 steps came from and that it is **not** a property of the caller's model.

### Changed
- `__version__` is `1.2.0`. Nothing existing was modified: the extension only appends exports.
- `tests/run_all.py` registers two more test modules.

### Notes
- The zero-loss-manifold decomposition `Delta = Delta_sel + Delta_approx` is an identity, but the claim that the
  two terms respond independently to their own interventions is **refuted** (1 clean comparison out of 18 over
  45 runs with 95% CIs). Probe-measured Delta overstates the realisable gain by 4-5x.

## Unreleased (1.1.0) -- loss-denominated extension

### Added
- `capacity_lens.cost`: constraint cost in **loss** units (`constraint_cost` via 30 CG Hessian-vector products),
  a certified **lower** bound (`certify_lower`), the constrained-local-minimum check (`is_constrained_local_min`)
  and an alignment prior for ranking only (`alignment_prior`). No upper bound is claimed: along real paths the
  minimum Hessian eigenvalue is negative (4/4 cells), so convexity fails.
- `capacity_lens.capacity_probe`: memorisation capacity with the four reproducibility rules built into the
  return value (budget, saturation verification, >=5 draws, architecture echo). Unsaturated runs return a
  lower bound plus a warning instead of a capacity.
- `capacity_lens.represent`: subset representativeness `rho'`, threshold calibration
  `tau = max(1.5*q95(baseline), 2.0)`, and a report that always carries `validity.window_steps`
  (the signal's rank correlation with post-retraining loss is 0.900 to ~100 steps, 0.600 by 1000).
- `capacity_lens.bit_curves`: activation-bit and pruning curves (saturation width, cliff and safe count).
- `capacity_lens.tradeoff`: encoder choice from two rate-distortion curves (crossover and autoencoder floor).
- Docs: `docs/cost`, `docs/capacity_probe`, `docs/represent`, `docs/bit_curves`, `docs/tradeoff` (+ `_cn`),
  each with a "can claim / cannot claim" pair of tables.

### Changed
- `__version__` is now `1.1.0`. Nothing existing was modified: the extension only appends exports.
- `tests/run_all.py` registers six new test modules.

### Notes
- `python tests/run_all.py` reports **200 passed** (128 existing + 72 new). The new suite is pytest-collectible
  (verified without pytest via a shim) but the tests were written to run under the zero-dependency path too.


All notable changes to the `capacity_lens` package. Versions are bumped in-tree; **nothing has been
published to PyPI**, so treats version numbers as development milestones rather than releases.

## 1.0.0 — 2026-11-07

### Added
- `capacity_dataset`: dataset reports (duplicates, saturation, review price), codec
  attribution (`codec_report`, `latent_report`) and a one-command demo. Runtime dependencies
  are unchanged (torch only).

## 0.9.0 — 2026-10-30

### Added
- **Strategy layer (heuristic, NOT certified)**: `retention_curve` (retention for several K with one probe
  training; identical to the per-K measurement, about 2.2x faster), `shortlist_rank_allocations` (ranks
  same-budget allocations with one forward pass each and returns the top k), plus `budget_ladder` and
  `choose_operating_point` (best allocation per budget level, the knee, and a one-dimensional cost
  preference). Also exported: `STRATEGY_DISCLAIMER`, `FLAT_TOL`, `REF_FLOOR`. Every strategy output
  states that it is not a bound.

### Fixed
- Candidate generation looped forever on a model whose parameter budget is below the minimum allocation
  (for example a single small `nn.Linear`). It now yields no candidate and reports
  `allocation_freedom = False` instead of hanging.

## 0.8.0 — 2026-10-25

### Added
- `plan_rank_allocation`, `uniform_rank_allocation`, `rank_plan_accuracy`, `rank_parameter_count` and
  `MIN_RANK`: **zero-training rank allocation**. The search is a coordinate descent on whole-network
  validation accuracy that uses forward passes only, and the guard never pins a layer below `MIN_RANK`
  because rank starvation is irreversible (measured: −0.205 retention, 0 of 6 seeds recovered). The
  water-filling reference spends the budget in full, since a single common rank is dragged down by the
  smallest cap. Measured locally on the **eligible** instances (reference accuracy >= 0.4): the top-3
  candidates ranked by this score contained the exhaustive best every time (5.3x fewer fine-tunes,
  Spearman rho median 0.90). On a 10.4M-parameter instance all 16 candidates were fine-tuned to verify
  this; with only the top-3 the cost would have been 7.1 minutes instead of 37.6.

## 0.7.0 — 2026-10-15

### Added
- `capacity_lens/compress.py`: the compression budget advisor. Certified side: `task_info_floor`
  (Fano, with the empirical `h_y` and a `balance_warning` when the balanced-class default is invalid),
  `capacity_floors` (codebook / capacity / per-dimension bit floors), `veto` (the necessary-only
  `capacity < R_IB` gate) and `tightness_interval`, which brackets the true task-relevant looseness
  between `I_lb / R_IB` and `H(y) / R_IB` — registered at **≤1.253×** (MNIST) and **≤1.917×**
  (CIFAR-10), i.e. the certificate is provably tight in matched units. Measured side, zero training:
  `partition_retention` (hard quantisation keeps **0.15–0.75** of `I(z;y)` at K=64, always below 1) and
  `partition_ceiling` (**2–3× loose**, sound in direction only).
- `python -m capacity_lens.compress`: the certified report as a command line (`--selftest` included);
  the measured sections need a trained model and stay in the campaign driver.
- `docs/compression-advisor.md` (+ the `_cn` twin): the module's evidence grades — **[CERT] / [MEAS] /
  [ARCH] / [LOOSE]** — and the boundaries it refuses to hide (the floor sits 10–30× below the practical
  knee; rank starvation is irreversible, bit starvation is QAT-recoverable; allocate only by
  whole-network evaluation on a validation split; every wall is protocol-relative).
- `tests/test_compress_advisor.py`: pins the registered numbers (`R_IB` 1.8367 / 1.2009, the two
  brackets, the veto boundary, the degenerate bit floor on MNIST) so a change in the arithmetic shows
  up in CI rather than in a report.

## 0.6.1 — 2026-10-05

### Added
- `k_wall_band(k_list, accs, acc_ref, rel_tols=(0.05, 0.10, 0.15))`: the practical wall at several retention
  tolerances. The wall is a threshold crossing, so on a flat gap curve its value is partly the criterion rather
  than the capacity — measured: a 2-point retention difference moved a located wall from 2048 to 512
  (`docs/scale-axes.md`, A2). `preflight_report` now returns the band (`wall_band`), exposes it in
  `items` (`wall_band`, `wall_band_wide`) and states it in the verdict when the band swings by a factor of 4 or
  more, because "quote it as an interval, not a number" is the honest form of a sensitivity-sensitive answer.

## 0.6.0 — 2026-09-30

### Added
- `excluded_set`, `coverage`, `false_exclusions` are now part of the package. They are the product's
  headline rule (`log K < R_IB` ⇒ the bottleneck provably cannot carry the task) and were previously
  reachable only from the experiment scripts; a rule that ships as a *product* belongs in the library.
- `pyproject.toml`: the library is pip-installable (`pip install -e .`), the version is read dynamically
  from `capacity_lens.__version__`, and the built wheel contains **only** `capacity_lens/` plus the
  license — `experiments/` (the evidence) and `reference/` (the documentation) stay in the repository.
- `tests/`: 71 cases covering the library's implementation invariants and published rules, plus the
  pre-registered criterion functions of the experiment scripts. Runs with pytest **or**
  `python tests/run_all.py` (the verified GPU environment has torch but no pytest).

### Removed
- `TrainMonitor`'s `overfit` flag (`H(Z) > R_IB`) and the `task_mi_estimate` argument of `step()`. The
  direction is unsound, not merely unverified: `H(Z)` is a representation-entropy **upper** bound on
  `I(X;T)` and systematically overestimates the task information (measured 5.36 nats vs the task's true
  4.16), so the comparison fires on the estimator's bias. Capacity-vs-task questions are decided by the
  Fano exclusion direction instead. An unverified verdict-shaped API is worse than no API.

### Fixed
- `GaussBottleneck` is now an actual channel: the representation is normalized to unit RMS (so the SNR,
  hence the nominal capacity, is defined), the noise is active at **train and eval** time (the earlier
  version applied it only while training, i.e. at evaluation it was not a channel at all), `capacity()`
  reports the Shannon bound, and `forward` follows the package's `(Z, idx)` convention with `idx = None`.
  A `normalize="per_dim"` mode is available when a per-dimension variance bound is required.
- `evaluate` tolerates a bottleneck that reports no discrete codes (`info = [None]`): a model written as
  `return self.fc2(z), [idx]` now works with either a `VQBottleneck` or a `GaussBottleneck`.
- `TrainMonitor.summary()` labels its quantities as **nats** (with the bit equivalent in parentheses); the
  earlier version printed "bits" over natural-log values.

## 0.5.0 — 2026-09-30

### Added
- `measured_wall(k_list, accs, acc_ref, rel_tol)`: the practical wall, i.e. the smallest `K` whose student
  retains (1 − rel_tol) of the reference accuracy — the number a deployment sizing decision should use.
- `looseness(rib, k_wall) = ln(k_wall) / rib`: how much lower the certified bound sits than the wall.
- `preflight_report(..., r_ib=...)` now also returns `k_wall` and `looseness`, adds the `practical_wall`
  item and appends the wall to the verdict string.

### Changed
- `kv_storage_capacity` moved from `CANDIDATE` to `PARTIALLY VERIFIED`: the storage tier and the per-token
  flow mechanism were verified on associative recall, with the measured caveat that the formula is an
  optimistic floor (the constant is 1.5–4× high and the factor grows with the sequence length).
- `gauss_capacity` documented as verified end-to-end **with** a usability caveat (a rigorous upper bound
  that overestimates what a trained encoder uses by ~5× on the measured task).

## Earlier versions (0.1 – 0.4)

No changelog was kept. By 0.4.0 the package contained the ten modules that exist today: the VQ and
Gaussian bottlenecks, the capacity formulas and the min/sum wiring bounds, the two-tier
`conditional_capacity` reading, the quantization and distillation screens, the Fisher diagnostics, the
geometry probe, the training/evaluation glue with the Fano inversion, and the preflight checklist.
