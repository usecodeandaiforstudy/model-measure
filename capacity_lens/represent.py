"""Subset representativeness: is a data subset unlike the full task?

Pure functions only: gradient magnitudes are supplied by the caller (one float per subset), so this module
does arithmetic and decision logic, never training and never I/O. That makes every test an exact number.

WHAT THE SCORE CAN AND CANNOT DO (measured; see reference/notes/subspace-exploration-summary.md)
    CAN    flag a subset that looks UNLIKE the full task (between-kind AUC 1.000 in the runs performed);
    CANNOT select the best subset (picking the smallest rho' is no better than random: -0.0004);
    CANNOT be read as an accuracy prediction.
    Every report therefore carries `validity.window_steps` and `boundaries`: the signal's rank correlation with
    post-retraining loss is 0.900 within about 100 optimisation steps and decays to 0.600 by 1000 steps.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence

__all__ = ["calibrate_threshold", "subset_rho_prime", "align_report", "window_from_trace",
           "subset_stationarity", "selftest"]

WINDOW_STEPS = 100
WINDOW_MEASURED_ON = "MNIST + small MLP, this repository (R104)"
STATIONARITY_MEASURED_ON = "probe-measured Delta overstates realisable gain by 4-5x (R119)"
TAU_FLOOR = 2.0
Q95_MULT = 1.5
MIN_BASELINES = 10


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of an already-sorted sequence. Deterministic, no numpy dependency."""
    if not sorted_vals:
        raise ValueError("empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def calibrate_threshold(baseline: Iterable[float], *, mult: float = Q95_MULT,
                        floor: float = TAU_FLOOR) -> Dict[str, object]:
    """tau = max(mult * q95(baseline), floor).

    The baseline must be aligned to the SAME baseline used for rho', i.e. representative subsets of the full
    task. Fewer than MIN_BASELINES points means the lower bound is not stable (measured CV 36% at 4 samples per
    arm vs 3.9% at a larger budget), so `stable` is returned False and the caller must not treat tau as final.
    """
    vals = sorted(float(v) for v in baseline)
    if not vals:
        raise ValueError("baseline must be non-empty")
    if any(v <= 0.0 for v in vals):
        raise ValueError("baseline values must be positive (they are gradient magnitudes)")
    q95 = _quantile(vals, 0.95)
    tau = max(mult * q95, floor)
    return {"tau": tau, "q95": q95, "floor": floor, "mult": mult,
            "n_baseline": len(vals), "stable": len(vals) >= MIN_BASELINES,
            "note": None if len(vals) >= MIN_BASELINES else
            f"fewer than {MIN_BASELINES} baseline subsets: the lower bound is not stable"}


def subset_rho_prime(aligns: Mapping[str, float], baseline: Iterable[float]) -> Dict[str, object]:
    """rho'(A) = align(A) / median(align of baseline).

    The median of the baseline is the normaliser, so the score is dimensionless and comparable across tasks.
    """
    base = sorted(float(v) for v in baseline)
    if not base:
        raise ValueError("baseline must be non-empty")
    med = _quantile(base, 0.5)
    if med <= 0.0:
        raise ValueError("median baseline must be positive")
    out = {k: float(v) / med for k, v in aligns.items()}
    return {"rho_prime": out, "normaliser": med, "n_baseline": len(base)}


def align_report(aligns: Mapping[str, float], baseline: Iterable[float], *,
                 window_steps: int = WINDOW_STEPS) -> Dict[str, object]:
    """Per-subset verdict plus the mandatory validity block.

    Returns dict with subsets (list of {name, rho_prime, verdict}), tau, tau_rule, validity, boundaries.

    `verdict` is "not-representative" when rho_prime >= tau and "representative" otherwise. It answers only
    "does this subset look unlike the full task"; it must never be read as "this subset is better".
    """
    cal = calibrate_threshold(baseline)
    rho = subset_rho_prime(aligns, baseline)
    tau = float(cal["tau"])
    subsets: List[Dict[str, object]] = []
    for name in sorted(rho["rho_prime"]):
        v = float(rho["rho_prime"][name])
        subsets.append({"name": name, "rho_prime": v,
                        "verdict": "not-representative" if v >= tau else "representative"})
    return {
        "subsets": subsets,
        "tau": tau,
        "tau_rule": "max(1.5 * q95(baseline), 2.0)",
        "calibration": cal,
        "validity": {
            "window_steps": window_steps,
            "window_source": ("caller" if window_steps != WINDOW_STEPS else "repository default"),
            "window_measured_on": WINDOW_MEASURED_ON,
            "what_it_predicts": "cost of using the subset, not the benefit of choosing it",
            "note": ("rank correlation with post-retraining loss is 0.900 up to about 100 steps and 0.600 by "
                     "1000 steps; always state the optimisation budget"),
            "caveat": ("window_steps defaults to 100, which was MEASURED IN THIS REPOSITORY on MNIST with a small "
                       "MLP. It is not a property of your model. Call window_from_trace(...) with your own "
                       "measurements to replace it."),
        },
        "boundaries": [
            "no absolute threshold: the measured within-kind discrimination does not support a yes/no verdict",
            "the score needs the full dataset (it uses the full-data gradient)",
            "selecting the smallest rho' subsets is no better than random",
            "cannot predict a subset's accuracy",
        ],
    }


def selftest() -> Dict[str, object]:
    """Exact check: baselines of 1.0 give tau=2.0, and rho'=4.0 must be flagged."""
    rep = align_report({"good": 1.0, "bad": 4.0}, [1.0] * 12)
    got = {s["name"]: s["verdict"] for s in rep["subsets"]}
    ok = (abs(rep["tau"] - 2.0) < 1e-12 and got["good"] == "representative"
          and got["bad"] == "not-representative" and rep["validity"]["window_steps"] == 100)
    return {"tau": rep["tau"], "verdicts": got, "ok": bool(ok)}


if __name__ == "__main__":
    print(selftest())


def window_from_trace(budgets: Sequence[float], rhos: Sequence[float], *, threshold: float = 0.9
                      ) -> Dict[str, object]:
    """Turn a MEASURED trace into the validity window, instead of trusting the repository default of 100.

    The caller sweeps the retraining budget, records the rank correlation between the signal and the final loss at
    each budget, and passes the two aligned sequences here. The window is the largest budget whose correlation is
    still at or above `threshold`; with no such budget the result is None and `ok` is False.

    Measured shape in this repository (MNIST, small MLP): 0.900 at 0-100 steps, 0.800 at 300, 0.600 at 1000.
    """
    bs = [float(b) for b in budgets]
    rs = [float(r) for r in rhos]
    if len(bs) != len(rs):
        raise ValueError("budgets and rhos must have the same length")
    if not bs:
        raise ValueError("inputs must be non-empty")
    if any(b < 0 for b in bs):
        raise ValueError("budgets must be non-negative")
    order = sorted(range(len(bs)), key=lambda i: bs[i])
    keep = [i for i in order if rs[i] >= threshold]
    if not keep:
        return {"window_steps": None, "ok": False, "threshold": threshold,
                "measured_on": "your trace", "n_points": len(bs),
                "note": "no budget reached the threshold: the signal is not usable on this model"}
    best = max(keep, key=lambda i: bs[i])
    return {"window_steps": bs[best], "ok": True, "threshold": threshold,
            "measured_on": "your trace", "n_points": len(bs),
            "rho_at_window": rs[best], "note": None}


def subset_stationarity(norm_full_grad_at_subset: float, baseline: Iterable[float]) -> Dict[str, object]:
    """The DUAL of rho_prime: how far a subset-only solution sits from being stationary on the FULL loss.

        S(A) = || grad L_full(theta*_A) || / median(|| grad L_full(theta*_A') ||)

    rho_prime measures the subset gradient at the FULL optimum ("does this subset look like the full task");
    this measures the full gradient at the SUBSET optimum ("is the subset solution stationary for the full task").
    A value near 0 means the subset solution nearly is a full-space stationary point; a large value means it is
    not, which is the normal case: a data-subset optimum is a feasible point on a manifold, not a local optimum of
    the full problem.

    The normaliser plays the same role as in rho_prime: it removes the scale of the gradient.
    """
    g = float(norm_full_grad_at_subset)
    if g < 0.0 or g != g:
        raise ValueError("gradient norm must be finite and non-negative")
    base = sorted(float(v) for v in baseline)
    if not base:
        raise ValueError("baseline must be non-empty")
    if any(v <= 0.0 for v in base):
        raise ValueError("baseline values must be positive")
    med = _quantile(base, 0.5)
    ratio = g / med
    return {"stationarity_ratio": ratio, "normaliser": med, "n_baseline": len(base),
            "near_stationary": bool(ratio < 2.0), "units": "dimensionless",
            "dual_of": "rho_prime",
            "note": STATIONARITY_MEASURED_ON}
