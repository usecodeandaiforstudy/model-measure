"""Splitting Delta into a selection term and an approximation term -- and stating what was refuted.

Pure arithmetic only: the three losses are measured elsewhere (training lives in experiments/), so this module
turns them into the two terms and attaches the caveats the experiments demanded. That mirrors `capacity_probe`,
which takes a `fit_fn` callback instead of training itself.

THE DEFINITIONS
    Delta        = L_probe(theta_ERM) - min_theta L_probe
    Delta_sel    = L_probe(theta_ERM) - L_probe(theta_dagger)       which point on the zero-loss manifold
    Delta_approx = L_probe(theta_dagger) - min_theta L_probe        the manifold is too small
    theta_dagger = argmin over the manifold of L_probe

    The sum is an identity, so the split cannot be wrong. What CAN be wrong is the claim that the two terms are
    controlled independently -- and that claim is REFUTED here (see below).

MEASURED REFUTATION (45 runs, 3 interventions x 3 widths x 5 seeds, 95% CIs)
    Of 18 comparisons between the two axes, ONE is clean. Noise augmentation and label smoothing move Delta_sel
    down (-0.09 to -0.42) but move Delta_approx up (+0.02 to +0.24); adding width moves Delta_approx down
    (-0.21 to -0.43) but also moves Delta_sel (+0.12 to +0.32). The single explanation that fits all of them:
    every one of those interventions changes the EFFECTIVE CAPACITY, so the two terms are two readings of one
    axis. `decompose_delta` therefore returns independent_terms_supported = False.

MEASURED OVERSTATEMENT
    The same manifold-best solution evaluated on a TEST set shows 0.06-0.13 of gain where the probe set shows
    0.32-0.60: about 80% of the apparent gain is memorising the probe set. `corrected_gain` divides by a measured
    factor and says so.
"""
from __future__ import annotations

from typing import Dict

__all__ = ["band_tolerance", "decompose_delta", "corrected_gain", "selftest"]

BAND_EPS = 0.10
OVERSTATEMENT = 4.5
REFUTATION = "1 clean comparison out of 18 (45 runs, 95% CIs, R119)"


def band_tolerance(fit_loss_star: float, eps: float = BAND_EPS) -> Dict[str, object]:
    """The tolerance band used in place of the exact zero-loss manifold: L_fit <= (1+eps) * L_fit*.

    An exact manifold is unusable in practice (a low-capacity model never reaches the minimum), so the measurements
    used a band. epsilon = 0.10 was used throughout; it is a choice, not a measurement.
    """
    f = float(fit_loss_star)
    if f < 0.0 or f != f:
        raise ValueError("fit_loss_star must be finite and non-negative")
    if eps < 0.0:
        raise ValueError("eps must be non-negative")
    return {"band_threshold": (1.0 + eps) * f, "eps": eps, "fit_loss_star": f, "units": "loss"}


def decompose_delta(probe_loss_erm: float, probe_loss_manifold_best: float,
                    probe_loss_oracle: float) -> Dict[str, object]:
    """Split Delta into Delta_sel and Delta_approx.

    Args
        probe_loss_erm             L_probe at the ERM solution (a point on the manifold)
        probe_loss_manifold_best   L_probe at the best point ON the manifold
        probe_loss_oracle          L_probe of a model that saw the probe set
    Returns delta_sel, delta_approx, delta, identity_residual, independent_terms_supported=False, and a note.

    Raises ValueError on non-finite inputs, and reports `ordering_ok=False` when the manifold-best point is worse
    than the ERM point (which would mean the constrained search failed, not that the theory is wrong).
    """
    a, b, c = float(probe_loss_erm), float(probe_loss_manifold_best), float(probe_loss_oracle)
    for name, v in (("probe_loss_erm", a), ("probe_loss_manifold_best", b), ("probe_loss_oracle", c)):
        if v != v or abs(v) == float("inf"):
            raise ValueError(f"{name} must be finite")
    d_sel = a - b
    d_app = b - c
    total = a - c
    return {"delta_sel": d_sel, "delta_approx": d_app, "delta": total,
            "identity_residual": abs(d_sel + d_app - total),
            "ordering_ok": bool(b <= a + 1e-12),
            "units": "loss (probe)",
            "independent_terms_supported": False,
            "refutation": REFUTATION,
            "note": ("the two terms are not independently controllable: selection-side interventions also raise "
                     "the approximation term, because they act on effective capacity")}


def corrected_gain(probe_gain: float, factor: float = OVERSTATEMENT) -> Dict[str, object]:
    """Convert a probe-measured gain into an expected real gain, using the measured overstatement factor.

    MEASURED, not derived: probe 0.32-0.60 vs test 0.06-0.13 on MNIST/MLP, i.e. a factor of about 4-5. This is a
    correction for that setting; it is not a law.
    """
    g = float(probe_gain)
    if g != g or abs(g) == float("inf"):
        raise ValueError("probe_gain must be finite")
    if factor <= 1.0:
        raise ValueError("factor must be > 1")
    return {"probe_gain": g, "corrected_gain": g / factor, "factor": factor,
            "units": "loss (probe -> expected test)",
            "measured": True,
            "measured_on": "MNIST + small MLP (R119)",
            "note": "an empirical correction for that setting, not a law"}


def selftest() -> Dict[str, object]:
    """Exact arithmetic: the identity must close, and the caveat flags must be set."""
    r = decompose_delta(0.60, 0.10, 0.02)
    c = corrected_gain(0.45)
    g = band_tolerance(0.004, 0.10)
    ok = (abs(r["delta_sel"] - 0.50) < 1e-12 and abs(r["delta_approx"] - 0.08) < 1e-12
          and r["identity_residual"] < 1e-12 and r["independent_terms_supported"] is False
          and abs(c["corrected_gain"] - 0.1) < 1e-12 and abs(g["band_threshold"] - 0.0044) < 1e-12)
    return {"delta_sel": r["delta_sel"], "delta_approx": r["delta_approx"],
            "corrected": c["corrected_gain"], "ok": bool(ok)}


if __name__ == "__main__":
    print(selftest())
