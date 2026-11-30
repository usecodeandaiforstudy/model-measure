"""Unconditional error floors from ambiguity in the *evaluation* data.

Pure functions only. This is the one bound in the library that needs no assumption about the model, the
optimiser, the hypothesis class or the training procedure -- only the existence of genuinely ambiguous examples
in the evaluation set, which is measurable.

THE ARGUMENT (two lines)
    An example whose two labels are equally likely (and indistinguishable given the input) forces every
    classifier to err on it with probability 1/2 -- that is the Bayes error of that example. If a fraction eta of
    the evaluation set is like that, then for ANY model

        P_e >= eta / 2 + (1 - eta) * clean_error  >=  eta / 2

    Because the clean part cannot contribute negative error, eta/2 is a floor that holds unconditionally.

HOW TO MEASURE eta
    Take a set of examples, duplicate each one with the two competing labels in the evaluation set, and measure
    the model's error on the pair. A model that errs on half of each pair is at the floor. In this repository the
    injection was done directly (a known fraction of labels randomised) and the bound held in 7/7 settings for
    eta = 0.0 ... 0.6.

WHAT THIS IS NOT
    * It is NOT a Fano bound. Fano needs R_IB and gives eps_lo (that lives in compress.py as `eps_for_rib`).
    * It does NOT apply to noise added to the TRAINING set: training label noise can be averaged out and creates
      no irreducible test-time error (two earlier attempts to claim otherwise were wrong and are recorded in
      reference/notes/input-space-delta.md).
    * It cannot certify a model is good; it only caps how good any model can be on this data.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

__all__ = ["ambiguity_floor", "ambiguity_needed", "error_floor", "accuracy_ceiling",
           "check_floor", "selftest"]

MAX_AMBIGUOUS_CLASSES = 2


def ambiguity_floor(eta: float) -> Dict[str, object]:
    """The unconditional floor P_e >= eta/2.

    eta is the fraction of the EVALUATION set that is genuinely ambiguous between two equally likely labels.
    """
    e = float(eta)
    if not 0.0 <= e <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    return {"eta": e, "floor": e / 2.0, "units": "error rate",
            "assumption": "two equally likely labels for each ambiguous example",
            "conditional_on_model": False,
            "n_ambiguous_classes": MAX_AMBIGUOUS_CLASSES}


def ambiguity_needed(floor: float) -> Dict[str, object]:
    """Inverse map: to CLAIM a floor of `floor` on error, how much ambiguity must exist? eta = 2 * floor."""
    f = float(floor)
    if not 0.0 <= f <= 0.5:
        raise ValueError("floor must be in [0, 0.5]")
    return {"floor": f, "eta_required": 2.0 * f, "units": "fraction of the evaluation set"}


def error_floor(eta: float, clean_error: float = 0.0) -> Dict[str, object]:
    """P_e >= eta/2 + (1-eta) * clean_error. With clean_error = 0 this reduces to ambiguity_floor."""
    e = float(eta); c = float(clean_error)
    if not 0.0 <= e <= 1.0 or not 0.0 <= c <= 1.0:
        raise ValueError("eta and clean_error must be in [0, 1]")
    return {"eta": e, "clean_error": c, "floor": e / 2.0 + (1.0 - e) * c, "units": "error rate"}


def accuracy_ceiling(eta: float) -> Dict[str, object]:
    """Best accuracy any model can reach if the clean part were predicted perfectly: 1 - eta/2."""
    e = float(eta)
    if not 0.0 <= e <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    return {"eta": e, "ceiling": 1.0 - e / 2.0, "units": "accuracy",
            "note": "an upper bound that assumes perfect prediction on the clean part, so it is optimistic"}


def check_floor(measured_errors: Sequence[float], etas: Sequence[float]) -> Dict[str, object]:
    """Audit a table of (eta, measured error) pairs against the floor.

    Returns per-point margins (measured - floor), the number of violations, and the worst violation.
    A negative margin means the floor was violated -- which would falsify the argument, not just the run.
    """
    ms = [float(m) for m in measured_errors]
    es = [float(e) for e in etas]
    if len(ms) != len(es):
        raise ValueError("lengths must match")
    if not ms:
        raise ValueError("inputs must be non-empty")
    margins: List[float] = [m - e / 2.0 for m, e in zip(ms, es)]
    viol = [i for i, g in enumerate(margins) if g < -1e-12]
    return {"margins": margins, "violations": viol, "n": len(ms),
            "n_violations": len(viol),
            "worst_margin": min(margins),
            "holds": not viol,
            "units": "error rate"}


def selftest() -> Dict[str, object]:
    """Exact checks: the floor, its inverse, and a violation detection."""
    a = ambiguity_floor(0.4)
    b = ambiguity_needed(0.2)
    c = accuracy_ceiling(0.4)
    d = check_floor([0.21, 0.35], [0.4, 0.4])
    ok = (abs(a["floor"] - 0.2) < 1e-12 and abs(b["eta_required"] - 0.4) < 1e-12
          and abs(c["ceiling"] - 0.8) < 1e-12
          and d["holds"] is True and abs(d["margins"][0] - 0.01) < 1e-12
          and check_floor([0.19], [0.4])["n_violations"] == 1)
    return {"floor": a["floor"], "ceiling": c["ceiling"], "margins": d["margins"], "ok": bool(ok)}


if __name__ == "__main__":
    print(selftest())
