# Ambiguity floors: how good can any model be on this data?

`capacity_lens.ambiguity`

The one bound in the library that needs **no assumption** about the model, the optimiser, the hypothesis class or
the training procedure. It needs only the existence of genuinely ambiguous examples in the **evaluation** data,
and that fraction is measurable.

## The argument (two lines)

An example whose two labels are equally likely, and indistinguishable given the input, forces every classifier to
err on it with probability 1/2 -- that is the Bayes error of that example. If a fraction `eta` of the evaluation
set is like that, then for ANY model

$$P_e \ge \frac{\eta}{2} + (1-\eta)\,\varepsilon_{\text{clean}} \ge \frac{\eta}{2}$$

The clean part cannot contribute negative error, so `eta/2` is unconditional.

## API

| function | meaning |
| --- | --- |
| `ambiguity_floor(eta)` | the floor `eta/2`, flagged `conditional_on_model=False` |
| `ambiguity_needed(floor)` | inverse: to claim a floor of `f` on error, `eta = 2f` must exist |
| `error_floor(eta, clean_error)` | the tighter form `eta/2 + (1-eta)*clean_error` |
| `accuracy_ceiling(eta)` | best achievable accuracy `1 - eta/2` (optimistic: assumes the clean part is perfect) |
| `check_floor(measured, etas)` | audits a table against the floor; reports margins and violations |

## Measured

| quantity | value |
| --- | --- |
| injection settings where the bound held | **7/7** for `eta = 0.0 ... 0.6` |
| example: MNIST floor vs measured wall (Fano side, in `compress.py`) | `eps_lo = 0.0315`, ratio **4.65x** |
| example: CIFAR floor vs measured wall (Fano side) | `eps_lo = 0.3570`, ratio **2.15x** |

## How to measure `eta`

Duplicate each example with its two competing labels inside the **evaluation** set and measure the model's error
on the pair. A model that errs on half of every pair sits exactly at the floor. In this repository the injection
was done directly (a known fraction of labels randomised) rather than by duplicating.

## Can claim / cannot claim

| can claim | cannot claim |
| --- | --- |
| a floor on the error of ANY model on this data, given `eta` | that training-set label noise creates a test-time floor (it does not; two earlier claims to that effect were wrong) |
| an accuracy ceiling `1 - eta/2` for the dataset | that no improvement is possible on the clean part |
| an audit that the floor was not violated | that a model is good because it is near the floor |

## Relation to the Fano side

`compress.py` computes `eps_for_rib(...)`, which is the error floor implied by an information budget. That route
needs `R_IB` and is loose (measured 4.65x / 2.15x). This module is the other route: it needs only a measured
ambiguity fraction and is **unconditional**. The two are complementary and are reported separately.
